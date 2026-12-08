"""Call the pinned llama.cpp build's quantizer directly (ctypes on libggml-base).

Why: E12 optimizes the importance matrix against the *actual* quantizer. Re-implementing
k-quants in Python would be a second implementation whose agreement with llama-quantize would
itself need proof. Calling `ggml_quantize_chunk` (the function `src/llama-quant.cpp:725/751`
calls) removes that gap. `verify_against_gguf()` proves byte equality on real tensors.

Geometry: k-quant super-blocks are 256 consecutive input columns; the imatrix is one
positive weight per input column, shared by every output row. Super-blocks are quantized
independently, so a column slab W[:, 256g:256(g+1)] with n_per_row=256 quantizes exactly as the
same columns inside a full row. `verify_slab_equivalence()` checks this claim on real data.
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path

import numpy as np
from gguf import GGMLQuantizationType as GT

# The llama.cpp tree, as the README has you set it.
_LLAMACPP = Path(os.environ["IMU_LLAMACPP"])


def _ggml_base() -> str:
    """Locate libggml-base, the shared library whose quantizer this module calls directly.

    `GGML_BASE_LIB` overrides the search outright. Otherwise the build directories are searched
    for each platform's library name, so a host that is not macOS does not need the override: the
    extension was hardcoded to `.dylib`, which made this module -- and therefore the whole search
    -- unloadable anywhere else, with nothing saying why.
    """
    override = os.environ.get("GGML_BASE_LIB")
    if override:
        return override
    root = _LLAMACPP
    tried = []
    for b in ("build-cpu", "build-metal"):
        for name in ("libggml-base.dylib", "libggml-base.so", "ggml-base.dll"):
            for d in (root / b / "bin", root / b / "lib", root / b):
                c = d / name
                tried.append(c)
                if c.is_file():
                    return str(c)
    raise FileNotFoundError(
        "cannot find libggml-base. Build llama.cpp as the README describes, or set GGML_BASE_LIB "
        "to the library path. Looked in:\n  " + "\n  ".join(str(x) for x in tried[:6]) + " ...")


LIB = _ggml_base()

_lib = ctypes.CDLL(LIB)  # CDLL releases the GIL during calls -> threads scale
_lib.ggml_quantize_chunk.restype = ctypes.c_size_t
_lib.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
                                     ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
_lib.ggml_quantize_init.argtypes = [ctypes.c_int]
_lib.ggml_row_size.restype = ctypes.c_size_t
_lib.ggml_row_size.argtypes = [ctypes.c_int, ctypes.c_int64]

_DEQ = {}
for _t, _fn in [(GT.Q3_K, "dequantize_row_q3_K"), (GT.Q4_K, "dequantize_row_q4_K"),
                (GT.Q5_K, "dequantize_row_q5_K"), (GT.Q6_K, "dequantize_row_q6_K"),
                (GT.IQ4_XS, "dequantize_row_iq4_xs")]:
    _f = getattr(_lib, _fn)
    _f.restype = None
    _f.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
    _DEQ[_t] = _f

SUPPORTED = tuple(_DEQ)


def row_size(qtype: GT, n_per_row: int) -> int:
    return int(_lib.ggml_row_size(int(qtype), n_per_row))


def quantize(x: np.ndarray, qtype: GT, imatrix: np.ndarray | None) -> np.ndarray:
    """x: float32 C-contiguous [nrows, n_per_row]; imatrix: float32 [n_per_row] or None.
    Returns the raw quantized bytes (uint8, nrows*row_size), identical to llama-quantize's."""
    assert x.dtype == np.float32 and x.flags.c_contiguous and x.ndim == 2
    nrows, n = x.shape
    assert n % 256 == 0, "k-quants need n_per_row % 256 == 0, or they fall back silently"
    if imatrix is not None:
        imatrix = np.ascontiguousarray(imatrix, dtype=np.float32)
        assert imatrix.shape == (n,)
    _lib.ggml_quantize_init(int(qtype))
    out = np.empty(nrows * row_size(qtype, n), dtype=np.uint8)
    _lib.ggml_quantize_chunk(int(qtype), x.ctypes.data, out.ctypes.data, 0, nrows, n,
                             None if imatrix is None else imatrix.ctypes.data)
    return out


def dequantize(q: np.ndarray, qtype: GT, nrows: int, n_per_row: int) -> np.ndarray:
    out = np.empty(nrows * n_per_row, dtype=np.float32)
    _DEQ[qtype](q.ctypes.data, out.ctypes.data, nrows * n_per_row)
    return out.reshape(nrows, n_per_row)


def quant_dequant(x: np.ndarray, qtype: GT, imatrix: np.ndarray | None) -> np.ndarray:
    nrows, n = x.shape
    return dequantize(quantize(x, qtype, imatrix), qtype, nrows, n)


def imatrix_weights_as_quantize_sees(sums: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """tools/quantize/quantize.cpp:196-212 (GGUF imatrix): e = sums/count, or 1 if count==0."""
    counts = np.asarray(counts, dtype=np.float32).reshape(-1)
    sums = np.asarray(sums, dtype=np.float32).reshape(-1)
    ne0 = sums.size // counts.size
    out = np.empty_like(sums)
    for j, c in enumerate(counts):
        out[j * ne0:(j + 1) * ne0] = sums[j * ne0:(j + 1) * ne0] / c if c > 0 else 1.0
    return out


def load_imatrix_as_quantize_sees(path: str) -> dict[str, np.ndarray]:
    from gguf import GGUFReader
    r = GGUFReader(path)
    sums, counts = {}, {}
    for t in r.tensors:
        n = str(t.name)
        if n.endswith(".in_sum2"):
            sums[n[:-8]] = np.array(t.data, dtype=np.float32)
        elif n.endswith(".counts"):
            counts[n[:-7]] = np.array(t.data, dtype=np.float32)
    return {k: imatrix_weights_as_quantize_sees(v, counts[k]) for k, v in sums.items() if k in counts}


def gguf_tensor_f32(reader, name: str) -> np.ndarray:
    """A GGUF tensor as float32 [ne1, ne0] (rows x input columns), from BF16/F16/F32 data."""
    t = next(t for t in reader.tensors if str(t.name) == name)
    ne0, ne1 = int(t.shape[0]), int(t.shape[1])
    if t.tensor_type == GT.BF16:
        raw = np.frombuffer(np.ascontiguousarray(t.data).tobytes(), dtype=np.uint16)
        x = (raw.astype(np.uint32) << 16).view(np.float32)
    elif t.tensor_type in (GT.F16, GT.F32):
        x = np.array(t.data).astype(np.float32)
    else:
        raise ValueError(f"{name}: {t.tensor_type.name} is not a float type")
    return np.ascontiguousarray(x.reshape(ne1, ne0))


def gguf_tensor_bytes(reader, name: str) -> tuple[np.ndarray, GT, int, int]:
    t = next(t for t in reader.tensors if str(t.name) == name)
    return np.ascontiguousarray(t.data).view(np.uint8).reshape(-1), t.tensor_type, int(t.shape[1]), int(t.shape[0])


def verify_against_gguf(bf16_gguf: str, quant_gguf: str, imatrix_gguf: str | None, names: list[str]) -> list[dict]:
    """Re-quantize `names` from the BF16 GGUF with the given imatrix; compare bytes with the
    quantized GGUF that llama-quantize produced. Also checks the slab (per-256-column) path."""
    from gguf import GGUFReader
    rb, rq = GGUFReader(bf16_gguf), GGUFReader(quant_gguf)
    im = load_imatrix_as_quantize_sees(imatrix_gguf) if imatrix_gguf else {}
    res = []
    for name in names:
        x = gguf_tensor_f32(rb, name)
        ref, qtype, nrows, n = gguf_tensor_bytes(rq, name)
        w = im.get(name)
        q = quantize(x, qtype, w)
        same = q.size == ref.size and bool(np.array_equal(q, ref))
        # slab path: quantize each 256-column slab with n_per_row=256, reassemble byte layout
        rs = row_size(qtype, n)
        bs = row_size(qtype, 256)
        slab_ok = True
        for g in range(n // 256):
            xs = np.ascontiguousarray(x[:, 256 * g:256 * (g + 1)])
            qs = quantize(xs, qtype, None if w is None else w[256 * g:256 * (g + 1)]).reshape(nrows, bs)
            full = q.reshape(nrows, rs)[:, g * bs:(g + 1) * bs]
            if not np.array_equal(qs, full):
                slab_ok = False
                break
        res.append(dict(tensor=name, type=qtype.name, shape=[nrows, n], bytes_equal=same, slab_equal=slab_ok,
                        has_imatrix=w is not None))
    return res


def _cli_verify(argv: list[str]) -> int:
    """ggml_quant.py verify <BF16.gguf> <QUANT.gguf> <imatrix.gguf|none> <tensor> [<tensor> ...]
    Exit 0 and print ALL_EQUAL only if every tensor re-quantized here is byte-identical to QUANT.gguf."""
    bf, qg, im, names = argv[0], argv[1], (None if argv[2] == "none" else argv[2]), argv[3:]
    ok = True
    for r in verify_against_gguf(bf, qg, im, names):
        print(r)
        ok = ok and r["bytes_equal"] and r["slab_equal"]
    print("ALL_EQUAL" if ok else "MISMATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    import sys, time
    if len(sys.argv) > 1 and sys.argv[1] == "verify":
        raise SystemExit(_cli_verify(sys.argv[2:]))
    B = os.environ["IMU_ART"]
    names = ["blk.3.ffn_up.weight", "blk.5.attn_q.weight", "blk.2.ffn_down.weight",   # Q4_K in Q4_K_M
             "blk.4.ffn_down.weight", "blk.0.attn_v.weight",                          # Q6_K in Q4_K_M
             "token_embd.weight"]                                                     # Q6_K, no imatrix
    t0 = time.time()
    for r in verify_against_gguf(f"{B}/gguf/npo_s0-BF16.gguf", f"{B}/gguf/npo_s0-Q4_K_M-ffndq4k.gguf",
                                 f"{B}/imatrix/npo_s0-calibration_datav3.imatrix.gguf", names):
        print(r)
    print(f"[{time.time()-t0:.1f}s] Q4_K_M checks done")
    for r in verify_against_gguf(f"{B}/gguf/npo_s0-BF16.gguf", f"{B}/gguf/npo_s0-Q3_K_M-oracle.gguf",
                                 f"{B}/imatrix/npo_s0-cond_forget_verbatim.imatrix.gguf",
                                 ["blk.3.ffn_up.weight", "blk.5.attn_q.weight", "blk.0.ffn_down.weight", "blk.1.attn_v.weight"]):
        print(r)
    # timing: microseconds per super-block for each type, with imatrix
    rng = np.random.default_rng(0)
    for qt, nrows, n in [(GT.Q4_K, 2048, 256), (GT.Q3_K, 2048, 256), (GT.Q6_K, 2048, 256), (GT.Q5_K, 2048, 256), (GT.IQ4_XS, 2048, 256)]:
        x = rng.standard_normal((nrows, n)).astype(np.float32) * 0.02
        w = rng.random(n).astype(np.float32) + 0.1
        quant_dequant(x, qt, w)
        t0 = time.time(); k = 5
        for _ in range(k):
            quant_dequant(x, qt, w)
        us = (time.time() - t0) / k / nrows * 1e6
        print(f"{qt.name:7s} {us:6.1f} us per 256-element super-block (quantize+dequantize, 1 thread)")
