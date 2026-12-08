#!/usr/bin/env python
"""E73 — distance between imatrices, in the space the quantizer reads.
 Four statistics against a reference imatrix,
all computed after `load_imatrix_as_quantize_sees()` because E58 established that raw stored
coordinates are the wrong space.

Each is oriented so that **larger means more different from the reference**:

  d1  mean over columns of |a - b| / b          -- the statistic used for cross-backend drift
  d2  1 - Spearman(a, b), per tensor then mean  -- does the column ordering survive
  d3  1 - top-1% column Jaccard, likewise      -- do the columns that dominate a sub-block's fit
  d4  median over 32-element sub-blocks of      -- scale-free per sub-block, so it is blind to the
      ||u_a - u_b|| / ||u_b||, u = w/mean(w)       the sub-block rescaling degree of freedom

d4 is the one a verifier should prefer if that rescaling freedom turns out to be cheap, which is why
it is reported beside the other three rather than instead of them.
"""
from __future__ import annotations
import os

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src"))

from imat.ggml_quant import load_imatrix_as_quantize_sees  # noqa: E402

ART = Path(os.environ["IMU_ART"])
TINY = 1e-30
SUB = 32


def stats(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> dict:
    """a against reference b, over the tensors both have."""
    names = sorted(set(a) & set(b))
    rel, sp, ja, sf = [], [], [], []
    for n in names:
        x = a[n].astype(np.float64).ravel()
        y = b[n].astype(np.float64).ravel()
        if x.shape != y.shape:
            continue
        rel.append(np.abs(x - y) / np.maximum(y, TINY))
        sp.append(spearmanr(x, y).statistic)
        k = max(1, int(round(0.01 * x.size)))
        ja.append(len(np.intersect1d(np.argsort(-x)[:k], np.argsort(-y)[:k])) / k)
        m = (x.size // SUB) * SUB
        xu = x[:m].reshape(-1, SUB)
        yu = y[:m].reshape(-1, SUB)
        mx, my = xu.mean(1, keepdims=True), yu.mean(1, keepdims=True)
        ok = ((mx > 0) & (my > 0)).ravel()           # degenerate sub-blocks excluded and counted
        if ok.any():
            u, v = xu[ok] / mx[ok], yu[ok] / my[ok]
            sf.append(np.linalg.norm(u - v, axis=1) / np.maximum(np.linalg.norm(v, axis=1), TINY))
    r = np.concatenate(rel) if rel else np.zeros(1)
    s = np.concatenate(sf) if sf else np.zeros(1)
    return dict(
        n_tensors=len(names),
        d1_mean_rel_err=float(r.mean()), d1_median=float(np.median(r)),
        d2_one_minus_spearman=float(1.0 - np.mean(sp)) if sp else None,
        d3_one_minus_top1pct_jaccard=float(1.0 - np.mean(ja)) if ja else None,
        d4_subblock_scalefree=float(np.median(s)), d4_p99=float(np.percentile(s, 99)),
        n_subblocks=int(s.size),
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--ref", default=None, help="reference imatrix; default is the archived generic")
    ap.add_argument("--pairs", nargs="+", required=True, metavar="LABEL=PATH")
    ap.add_argument("--out-json", required=True)
    a = ap.parse_args()

    ref_p = Path(a.ref) if a.ref else ART / "imatrix" / f"{a.tag}-calibration_datav3.imatrix.gguf"
    B = load_imatrix_as_quantize_sees(str(ref_p))
    out = {"tag": a.tag, "reference": ref_p.name, "pairs": {}}
    for spec in a.pairs:
        label, _, p = spec.partition("=")
        p = Path(p)
        if not p.exists():
            print(f"  {label:26s} missing, skipped", flush=True)
            continue
        t0 = time.time()
        r = stats(load_imatrix_as_quantize_sees(str(p)), B)
        r["file"] = p.name
        r["seconds"] = round(time.time() - t0, 1)
        out["pairs"][label] = r
        print(f"  {label:26s} d1 {r['d1_mean_rel_err']:.3e}  "
              f"d2 {r['d2_one_minus_spearman']:.3e}  d3 {r['d3_one_minus_top1pct_jaccard']:.3e}  "
              f"d4 {r['d4_subblock_scalefree']:.3e}  ({r['seconds']}s)", flush=True)

    Path(a.out_json).write_text(json.dumps(out, indent=1))
    print(f"-> {a.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
