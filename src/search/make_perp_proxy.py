#!/usr/bin/env python
"""Build the P-perp proxy: the forget-loss gradient with its public-text-collinear part removed.

`--check` regenerates a proxy that already exists and compares the two, which pins the
projection convention rather than assuming it.

P_perp = g_forget - (<g_forget, g_public> / <g_public, g_public>) * g_public

with the inner products taken over all tensors at once (one global coefficient), matching the
single global cosine the optimizer reports.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PROXY = ROOT / "results" / "search_proxy"


def build(tag: str, mode: str):
    g = dict(np.load(PROXY / f"{tag}_grad.npz"))
    r = dict(np.load(PROXY / f"{tag}_retain.npz"))
    # the proxy files carry a JSON metadata entry alongside the arrays; carry it through untouched
    meta = {k: v for k, v in g.items() if not np.issubdtype(np.asarray(v).dtype, np.floating)}
    g = {k: v for k, v in g.items() if k not in meta}
    r = {k: v for k, v in r.items() if np.issubdtype(np.asarray(v).dtype, np.floating)}
    names = sorted(set(g) & set(r))
    missing = sorted((set(g) | set(r)) - set(names))
    if missing:
        print(f"  [note] {len(missing)} tensors in only one proxy, skipped: {missing[:3]}")
    if mode == "global":
        num = sum(float(np.dot(g[n].ravel().astype(np.float64), r[n].ravel().astype(np.float64)))
                  for n in names)
        den = sum(float(np.dot(r[n].ravel().astype(np.float64), r[n].ravel().astype(np.float64)))
                  for n in names)
        coef = {n: num / den for n in names}
    else:
        coef = {}
        for n in names:
            gr, rr = g[n].ravel().astype(np.float64), r[n].ravel().astype(np.float64)
            d = float(np.dot(rr, rr))
            coef[n] = (float(np.dot(gr, rr)) / d) if d > 0 else 0.0
    out = {n: (g[n].astype(np.float64) - coef[n] * r[n].astype(np.float64)).astype(g[n].dtype)
           for n in names}
    out.update(meta)
    eg = sum(float((g[n].astype(np.float64) ** 2).sum()) for n in names)
    ep = sum(float((out[n].astype(np.float64) ** 2).sum()) for n in names)
    return out, ep / eg if eg > 0 else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("tags", nargs="+")
    ap.add_argument("--mode", default="global", choices=["global", "pertensor"])
    ap.add_argument("--check", action="store_true",
                    help="compare against an existing perp proxy instead of writing")
    a = ap.parse_args()
    rc = 0
    for tag in a.tags:
        dst = PROXY / f"{tag}_perp.npz"
        out, share = build(tag, a.mode)
        if a.check:
            if not dst.exists():
                print(f"{tag}: no existing proxy to check against")
                rc = 1
                continue
            have = dict(np.load(dst))
            keys = sorted(k for k in (set(have) & set(out))
                          if np.issubdtype(np.asarray(out[k]).dtype, np.floating))
            worst = max((float(np.abs(have[n].astype(np.float64)
                                      - out[n].astype(np.float64)).max()) for n in keys),
                        default=float("nan"))
            scale = max((float(np.abs(have[n]).max()) for n in keys), default=1.0)
            ok = worst <= 1e-6 * max(scale, 1e-30)
            print(f"{tag}: mode={a.mode} energy share {share:.4f}  "
                  f"max|diff| {worst:.3e} (scale {scale:.3e})  {'MATCH' if ok else 'DIFFERS'}")
            rc = rc or (0 if ok else 2)
        else:
            if dst.exists():
                print(f"{tag}: exists, skipping")
                continue
            np.savez(dst, **out)
            print(f"{tag}: wrote {dst.name}, P_perp keeps {share:.4f} of the gradient's energy")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
