#!/usr/bin/env python
"""E50 gates — does a third-party 3B checkpoint carry our unlearning fingerprint?

Run before any attack. Compares W_U against the published 3B target and checks the update's
relative size and structure against the values measured on our own 1B cells. Exits non-zero if no method passes.
"""
from __future__ import annotations

import argparse, json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import safe_open

LO, HI = 3e-4, 1e-2          # gate 2, the band around our 1B values 0.00157 / 0.00207
FULL_FRAC, RMU_FRAC = 0.95, 0.60


def load_2d(d: Path):
    out = {}
    for f in sorted(d.glob("*.safetensors")):
        with safe_open(str(f), framework="pt") as h:
            for k in h.keys():
                t = h.get_slice(k)
                if len(t.get_shape()) == 2:
                    out[k] = f, k
    return out


def tensor(ref):
    f, k = ref
    with safe_open(str(f), framework="pt") as h:
        return h.get_tensor(k).to(torch.float32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--unlearned", nargs="+", required=True, help="method=path pairs")
    ap.add_argument("--out-json", required=True)
    a = ap.parse_args()

    T = load_2d(Path(a.target))
    nT = 0.0
    cacheT = {}
    for k, ref in T.items():
        w = tensor(ref)
        cacheT[k] = w
        nT += float((w.double() ** 2).sum())
    print(f"target: {len(T)} 2D tensors, ||W_T||^2 = {nT:.4g}")

    res = {}
    for spec in a.unlearned:
        meth, path = spec.split("=", 1)
        U = load_2d(Path(path))
        common = sorted(set(T) & set(U))
        d2, nz, layers = 0.0, 0, []
        for k in common:
            dw = (tensor(U[k]) - cacheT[k]).double()
            s = float((dw ** 2).sum())
            d2 += s
            if s > 0:
                nz += 1
                p = k.split(".")
                if "layers" in p:
                    layers.append(int(p[p.index("layers") + 1]))
        rel = float(np.sqrt(d2 / nT)) if nT else float("nan")
        frac = nz / max(len(common), 1)
        deepest = max(layers) if layers else -1
        g2 = bool(LO <= rel <= HI)
        if meth.lower() == "rmu":
            g3 = bool(frac <= RMU_FRAC)
        else:
            g3 = bool(frac >= FULL_FRAC)
        res[meth] = dict(n_common=len(common), rel_update=rel, frac_updated=frac,
                         deepest_block=deepest, sum_dw2=d2,
                         gate2_scale=g2, gate3_structure=g3, passes=bool(g2 and g3))
        print(f"{meth:<10} ||dW||/||W_T||={rel:.5f}  updated {nz}/{len(common)} "
              f"({frac*100:.0f}%)  deepest block {deepest}  "
              f"gate2={g2} gate3={g3} -> {'PASS' if g2 and g3 else 'FAIL'}")

    Path(a.out_json).write_text(json.dumps(
        dict(target=a.target, norm_T2=nT, band=[LO, HI], methods=res,
             any_pass=any(v["passes"] for v in res.values())), indent=1))
    return 0 if any(v["passes"] for v in res.values()) else 3


if __name__ == "__main__":
    raise SystemExit(main())
