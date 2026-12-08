#!/usr/bin/env python
"""Cosine similarity between the forget-set gradient and the public-text (retain) gradient, per cell.

One global value per cell: inner products summed over every weight matrix the search touches (the
2-D tensors in the proxy files), the same convention as make_perp_proxy.py's single global projection
coefficient. Recomputes results/altproxy_proxy_cos.json from the stored proxies and reports the largest
difference from the recorded values.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PX = ROOT / "results" / "search_proxy"


def main() -> int:
    per_cell = {}
    for m in ("npo", "graddiff", "rmu"):
        for s in range(3):
            g, r = np.load(PX / f"{m}_s{s}_grad.npz"), np.load(PX / f"{m}_s{s}_retain.npz")
            names = sorted(n for n in set(g.files) & set(r.files) if g[n].ndim == 2)
            dot = gg = rr = 0.0
            for n in names:
                a, b = g[n].astype(np.float64).ravel(), r[n].astype(np.float64).ravel()
                dot += float(a @ b); gg += float(a @ a); rr += float(b @ b)
            per_cell[f"{m}_s{s}"] = dot / np.sqrt(gg * rr)
            print(f"{m}_s{s}: cos {per_cell[f'{m}_s{s}']:.4f} over {len(names)} tensors", flush=True)
    by_method = {m: float(np.mean([v for k, v in per_cell.items() if k.startswith(m + "_")]))
                 for m in ("npo", "graddiff", "rmu")}
    out = dict(per_cell=per_cell, by_method=by_method, min=min(per_cell.values()), max=max(per_cell.values()),
               n_tensors=len(names), convention="global over all 2-D proxy tensors")
    rec = ROOT / "results" / "altproxy_proxy_cos.json"
    if rec.exists():
        old = json.loads(rec.read_text())["per_cell"]
        out["max_abs_diff_vs_recorded"] = max(abs(per_cell[k] - old[k]) for k in old)
        print(f"largest difference from the recorded file: {out['max_abs_diff_vs_recorded']:.2e}")
    (ROOT / "results" / "altproxy_proxy_cos_recomputed.json").write_text(json.dumps(out, indent=1) + "\n")
    if not rec.exists():
        # A fresh run has nothing recorded to compare against, so this becomes the record.
        rec.write_text(json.dumps({k: out[k] for k in ("per_cell", "by_method", "min", "max")},
                                  indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
