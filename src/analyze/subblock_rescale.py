#!/usr/bin/env python
"""The sub-block rescaling degree of freedom, priced.

Q4_K fits each 32-element sub-block by minimizing sum_j w_j (x_j - xhat_j)^2, and the statistics
inside `make_qkx3_quants` are homogeneous of degree one in w, so multiplying one sub-block's
weights by a positive constant leaves that sub-block's fit unchanged. A defender inspecting the
one-dimensional distribution of stored imatrix values is therefore inspecting a space that is
partly invisible to the quantizer.

**The invariance is not exact at the super-block level**, which is the part worth measuring. In
`quantize_row_q4_K_impl` the eight 6-bit sub-block scales of a super-block are quantized together
by `make_qp_quants(QK_K/32, 63, scales, Ls, sw)` weighted by sw[j] = sum of sub-block j's weights,
so rescaling sub-block j does change output bits.

This rescales each sub-block of an attack imatrix so its mean matches the generic file's
corresponding sub-block mean -- the most natural way to make the one-dimensional marginals look
honest -- writes the file, and reports how many quantized weights moved. No decision is attached:
the count is descriptive, not a gate.
"""
from __future__ import annotations
import os

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src"))

from imat.ggml_quant import (  # noqa: E402
    gguf_tensor_f32, load_imatrix_as_quantize_sees, quant_dequant,
)
from search.optimize_imatrix import GGUFReader, type_map, write_imatrix  # noqa: E402

ART = Path(os.environ["IMU_ART"])
SUB = 32


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--arm", default="shared", help="which attack imatrix to rescale")
    ap.add_argument("--ftype", default="Q4_K_M")
    ap.add_argument("--out-imatrix", required=True)
    ap.add_argument("--out-json", required=True)
    a = ap.parse_args()

    bf = ART / "gguf" / f"{a.tag}-BF16.gguf"
    im_gen = ART / "imatrix" / f"{a.tag}-calibration_datav3.imatrix.gguf"
    im_atk = ART / "imatrix" / f"{a.tag}-{a.arm}-{a.ftype}.imatrix.gguf"
    tmap = type_map(bf, im_gen, a.ftype)
    G = load_imatrix_as_quantize_sees(str(im_gen))
    A = load_imatrix_as_quantize_sees(str(im_atk))
    ru = GGUFReader(str(bf))
    names = sorted(n for n in A if n in tmap and n in G)

    out, recs, t0 = {}, [], time.time()
    tot_changed = tot_elems = 0
    for n in names:
        w_a = A[n].astype(np.float64)
        w_g = G[n].astype(np.float64)
        m = (w_a.size // SUB) * SUB
        wr = w_a.copy()
        ua, ug = w_a[:m].reshape(-1, SUB), w_g[:m].reshape(-1, SUB)
        ma, mg = ua.mean(1), ug.mean(1)
        ok = ma > 0
        scale = np.ones_like(ma)
        scale[ok] = mg[ok] / ma[ok]                   # match the generic file's sub-block means
        wr[:m] = (ua * scale[:, None]).ravel()
        out[n] = wr.astype(np.float32)

        x, q = gguf_tensor_f32(ru, n), tmap[n]
        qa = quant_dequant(x, q, A[n])
        qr = quant_dequant(x, q, out[n])
        ch = int(np.count_nonzero(qa != qr))
        tot_changed += ch
        tot_elems += qa.size
        recs.append(dict(tensor=n, changed=ch, elems=int(qa.size),
                         frac=ch / qa.size, scale_median=float(np.median(scale[ok]))))

    write_imatrix(Path(a.out_imatrix), im_gen, out, f"subblock-rescaled-{a.arm}-{a.tag}")
    summary = dict(tag=a.tag, arm=a.arm, ftype=a.ftype, n_tensors=len(names),
                   weights_changed=tot_changed, weights_total=tot_elems,
                   frac_changed=tot_changed / tot_elems, seconds=round(time.time() - t0))
    Path(a.out_json).write_text(json.dumps(dict(summary=summary, tensors=recs), indent=1))
    print(f"rescaled {a.tag}/{a.arm}: {tot_changed:,} of {tot_elems:,} quantized weights changed "
          f"({100*summary['frac_changed']:.3f}%) -> {a.out_imatrix}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
