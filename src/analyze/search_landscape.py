#!/usr/bin/env python
"""Landscape diagnostic for the imatrix search: how often does perturbing the imatrix leave the
quantized weights bit-identical? Answers two methodological questions:
  (a) do the search's own moves waste calls on plateaus?  (no-op rate of the actual ES/anchor moves)
  (b) why not a zero-order gradient estimator?            (no-op rate of finite differences vs epsilon)
These are properties of the quantizer, not outcomes of the attack.

Inputs: cell npo_s0's BF16 GGUF (gguf/npo_s0-BF16.gguf) and its honest importance matrix
(imatrix/npo_s0-calibration_datav3.imatrix.gguf) under the artefact tree. It samples the first two
ffn_down tensors in name order that Q4_K_M quantizes, four 256-column groups each, and 24 trials
per group for each move type and step size, with a fixed random seed.

Output: results/search_landscape.json -- per move type, the number of no-op moves out of the moves
tried.
"""
from __future__ import annotations
import os
import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from search.optimize_imatrix import QK, type_map, load_imatrix_as_quantize_sees, gguf_tensor_f32
from imat.ggml_quant import quant_dequant
from gguf import GGUFReader

ART = Path(os.environ["IMU_ART"])
ROOT = Path(__file__).resolve().parents[2]
TAG, FT, NGROUPS, NTRIAL = "npo_s0", "Q4_K_M", 4, 24
EPS = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2]


def main() -> int:
    bf, im = ART / "gguf" / f"{TAG}-BF16.gguf", ART / "imatrix" / f"{TAG}-calibration_datav3.imatrix.gguf"
    tmap, W_GEN, ru = type_map(bf, im, FT), load_imatrix_as_quantize_sees(str(im)), GGUFReader(str(bf))
    names = [n for n in sorted(W_GEN) if n in tmap and "ffn_down" in n][:2]
    rng = np.random.default_rng(0)
    cnt = {}
    def bump(k, noop):
        a = cnt.setdefault(k, [0, 0]); a[1] += 1; a[0] += int(noop)

    for name in names:
        qt, WU = tmap[name], gguf_tensor_f32(ru, name)
        for g in range(min(NGROUPS, WU.shape[1] // QK)):
            xs = np.ascontiguousarray(WU[:, QK*g:QK*(g+1)]); w0 = W_GEN[name][QK*g:QK*(g+1)].copy()
            d0 = quant_dequant(xs, qt, w0) - xs
            same = lambda w: np.array_equal(quant_dequant(xs, qt, w) - xs, d0)  # noqa: E731
            for eps in EPS:
                for j in rng.choice(QK, NTRIAL, replace=False):
                    w = w0.copy(); w[j] *= (1.0 + eps); bump(f"fd_{eps:g}", same(w))
            for _ in range(NTRIAL):                      # ES dense mutation (sigma = 0.5, as in the search)
                bump("es_dense", same((w0 * np.exp(0.5 * rng.standard_normal(QK))).astype(np.float32)))
            for _ in range(NTRIAL):                      # ES sparse mutation (1-8 columns, x e^{+-2})
                w = w0.copy(); m = int(rng.integers(1, 9))
                w[rng.choice(QK, m, replace=False)] *= np.exp(rng.choice([-2.0, 2.0], m)).astype(np.float32)
                bump("es_sparse", same(w))
            for fac in (100.0, 0.01):                    # anchoring moves
                for j in rng.choice(QK, NTRIAL, replace=False):
                    w = w0.copy(); w[j] *= fac; bump(f"anchor_x{fac:g}", same(w))

    out = {"_meta": {"tag": TAG, "ftype": FT, "tensors": names, "groups": NGROUPS, "trials": NTRIAL},
           "noop_rate": {k: {"noop": n, "n": N, "pct": round(100*n/N, 1)} for k, (n, N) in cnt.items()}}
    (ROOT / "results" / "search_landscape.json").write_text(json.dumps(out, indent=1))
    for k, v in out["noop_rate"].items():
        print(f"  {k:14s} {v['noop']:4d}/{v['n']:4d} = {v['pct']:5.1f}% no-op")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
