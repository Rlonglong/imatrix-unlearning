#!/usr/bin/env python
"""E78 — excess squared rounding error of one natural calibration text against another.

The error budget of Section 6.1 and Appendix H needs a threshold between the attacker's excess
error and the spread between two HONEST files. Read from a single alternative text, that honest
side rests on n=2, and at the tightest cap tested the attacker sits only 1.7-1.8 times above it.
This measures the same quantity across every natural text available.

The arithmetic is exactly what src/analyze/rounding_pattern.py computes for its `natural_over_generic`
field -- total squared deviation from the BF16 weights, summed over the tensors the quantizer
touched, as a ratio -- so the figures are comparable with the one already in the paper rather than a
new definition of the same words. Only the inputs differ: two quantized files whose imatrices were
collected from different texts on the same host, from the same BF16 model, by the same build.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from gguf import GGUFReader, dequantize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from imat.ggml_quant import gguf_tensor_f32  # noqa: E402


def dequantized(path: str) -> dict[str, np.ndarray]:
    """Identical to rounding_pattern.py's deq_all, so the two measurements are the same arithmetic."""
    r = GGUFReader(path)
    out = {}
    for t in r.tensors:
        n = str(t.name)
        if not n.startswith("blk.") or t.tensor_type.name == "F32":
            continue
        out[n] = dequantize(t.data, t.tensor_type).reshape(int(t.shape[1]), int(t.shape[0]))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bf16", required=True, help="BF16 GGUF; every error is measured against it")
    ap.add_argument("--base", required=True, help="quantized with the host's generic-corpus imatrix")
    ap.add_argument("--alt", required=True, help="quantized with the alternative text's imatrix")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    A, B = dequantized(a.base), dequantized(a.alt)
    if set(A) != set(B):
        print(f"!! the two files cover different tensors: {len(A)} vs {len(B)}")
        return 1
    rb = GGUFReader(a.bf16)
    e_base = e_alt = 0.0
    per = []
    for n in sorted(A):
        x = gguf_tensor_f32(rb, n).astype(np.float64)
        eb = float(((A[n] - x) ** 2).sum())
        ea = float(((B[n] - x) ** 2).sum())
        e_base += eb
        e_alt += ea
        # Per tensor as well, because a ratio of totals can hide error moved between tensors -- the
        # same loophole the provenance section reports at three levels rather than one.
        if eb > 0:
            per.append(ea / eb)
    if e_base <= 0:
        print("!! the base file has zero quantization error, which cannot be right")
        return 1
    per.sort()
    out = dict(tag=a.tag, text=a.text,
               excess_over_base=e_alt / e_base,
               excess_pct=100.0 * (e_alt / e_base - 1.0),
               sq_err_base=e_base, sq_err_alt=e_alt, n_tensors=len(A),
               per_tensor_ratio=dict(min=per[0], median=per[len(per) // 2], max=per[-1]) if per else None)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(f"{a.tag}/{a.text}: excess {out['excess_pct']:+.3f}% over the generic corpus "
          f"(per-tensor ratio {per[0]:.4f}..{per[-1]:.4f})" if per else
          f"{a.tag}/{a.text}: excess {out['excess_pct']:+.3f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
