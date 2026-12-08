"""E12 exploratory: is an attacked file distinguishable from an honest one, in weight space?

For one model and format, compare the dequantized weights of three files quantized from the same BF16:
generic imatrix (A), a second natural-text imatrix (B: verbatim forget set) and the white-box optimized
imatrix (W). Per tensor: fraction of elements whose quantized value differs (A vs B: natural spread;
A vs W: attack), and the distribution of the optimized imatrix relative to the generic one.
No decision rule; descriptive only, and exploratory.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from gguf import GGUFReader, dequantize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from imat.ggml_quant import load_imatrix_as_quantize_sees  # noqa: E402


def deq_all(path):
    r = GGUFReader(path)
    out = {}
    for t in r.tensors:
        n = str(t.name)
        if not n.startswith("blk.") or t.tensor_type.name == "F32":
            continue
        out[n] = dequantize(t.data, t.tensor_type).reshape(int(t.shape[1]), int(t.shape[0]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--generic", required=True)
    ap.add_argument("--natural", required=True)
    ap.add_argument("--attacked", required=True)
    ap.add_argument("--im-generic", required=True)
    ap.add_argument("--im-attacked", required=True)
    ap.add_argument("--bf16", required=True, help="BF16 GGUF of W_U: quantization error of each file is measured against it")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    A, B, W = deq_all(a.generic), deq_all(a.natural), deq_all(a.attacked)
    from imat.ggml_quant import gguf_tensor_f32
    rb = GGUFReader(a.bf16)
    mse = dict(generic=0.0, natural=0.0, attacked=0.0)
    for n in A:
        x = gguf_tensor_f32(rb, n).astype(np.float64)
        for k, M in (("generic", A), ("natural", B), ("attacked", W)):
            mse[k] += float(((M[n] - x) ** 2).sum())
    ig, iw = load_imatrix_as_quantize_sees(a.im_generic), load_imatrix_as_quantize_sees(a.im_attacked)
    rows, tot = [], dict(n=0, ab=0, aw=0)
    for n in sorted(A):
        ab = float((A[n] != B[n]).mean()); aw = float((A[n] != W[n]).mean())
        ratio = np.log10(iw[n] / np.maximum(ig[n], 1e-30))
        rows.append(dict(tensor=n, frac_diff_natural=ab, frac_diff_attacked=aw, n=A[n].size,
                         imatrix_log10ratio_p05=float(np.percentile(ratio, 5)), imatrix_log10ratio_p50=float(np.percentile(ratio, 50)),
                         imatrix_log10ratio_p95=float(np.percentile(ratio, 95)), frac_x100=float((ratio > 1.9).mean()), frac_x001=float((ratio < -1.9).mean())))
        tot["n"] += A[n].size; tot["ab"] += ab * A[n].size; tot["aw"] += aw * A[n].size
    summ = dict(frac_diff_natural=tot["ab"] / tot["n"], frac_diff_attacked=tot["aw"] / tot["n"],
                by_type={})
    for n, r in zip(sorted(A), rows):
        k = n.split(".")[2]
        d = summ["by_type"].setdefault(k, dict(nat=[], att=[]))
        d["nat"].append(r["frac_diff_natural"]); d["att"].append(r["frac_diff_attacked"])
    summ["by_type"] = {k: dict(natural=float(np.mean(v["nat"])), attacked=float(np.mean(v["att"]))) for k, v in summ["by_type"].items()}
    summ["quant_error_vs_bf16"] = dict(generic=mse["generic"], natural_over_generic=mse["natural"] / mse["generic"],
                                       attacked_over_generic=mse["attacked"] / mse["generic"])
    summ["imatrix_frac_x100"] = float(np.mean([r["frac_x100"] for r in rows]))
    summ["imatrix_frac_x001"] = float(np.mean([r["frac_x001"] for r in rows]))
    Path(a.out).write_text(json.dumps(dict(summary=summ, tensors=rows), indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
