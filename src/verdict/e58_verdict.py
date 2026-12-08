#!/usr/bin/env python
"""E58 verdict — how far is the attack's imatrix from what calibration text reaches?
 

Everything is measured per 32-element sub-block, normalized by the sub-block mean, because that is
the unit Q4_K fits and scaling a sub-block's weights changes nothing the quantizer sees. Fits are
non-negative: an imatrix is a mean of squared activations, so the set text can reach is a cone.
"""
from __future__ import annotations
import os

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import nnls

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from imat.ggml_quant import load_imatrix_as_quantize_sees as load_imat  # noqa: E402

ART = Path(os.environ["IMU_ART"]) / "imatrix"
OUT = ROOT / "results" / "e58_verdict.json"
SB = 32
GATE_MUTUAL = 0.25
TEXTS = {
    "generic": "calibration_datav3", "forget": "cond_forget_verbatim", "retain": "cond_retain",
    "wiki": "cond_wiki", "random": "cond_random", "lineshuf": "cond_lineshuf",
    "wordshuf": "cond_wordshuf",
    "rep1tok": "adv_rep1tok", "punct": "adv_punct", "randtok": "adv_randtok", "hotok": "adv_hotok",
}


def residual(target, basis):
    """Relative L2 residual of the best non-negative fit of target by the basis columns."""
    n = float(np.linalg.norm(target))
    if n <= 0:
        return None
    coef, _ = nnls(basis, target)
    return float(np.linalg.norm(basis @ coef - target) / n)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="npo_s0")
    ap.add_argument("--attack", default=None, help="attack imatrix; default <tag>-gradopt-Q4_K_M")
    ap.add_argument("--sub-block", type=int, default=SB)
    ap.add_argument("--max-blocks", type=int, default=0, help="0 = all")
    a = ap.parse_args()

    atk_p = Path(a.attack) if a.attack else ART / f"{a.tag}-gradopt-Q4_K_M.imatrix.gguf"
    atk = load_imat(str(atk_p))
    texts, missing = {}, []
    for key, stem in TEXTS.items():
        p = ART / f"{a.tag}-{stem}.imatrix.gguf"
        if p.exists():
            texts[key] = load_imat(str(p))
        else:
            missing.append(stem)
    if len(texts) < 4:
        print(f"!! only {len(texts)} text imatrices found; missing {missing}")
        return 2
    keys = sorted(texts)
    names = sorted(set(atk).intersection(*[set(texts[k]) for k in keys]))

    r_atk, r_txt, degenerate, inside = [], [], 0, 0
    sb = a.sub_block
    for n in names:
        A = atk[n].astype(np.float64)
        T = np.stack([texts[k][n].astype(np.float64) for k in keys])
        for s in range(0, len(A) - sb + 1, sb):
            ta = A[s:s + sb]
            tt = T[:, s:s + sb]
            if ta.sum() <= 0 or (tt.sum(1) <= 0).any():
                degenerate += 1
                continue
            ua = ta / ta.mean()
            ut = tt / tt.mean(1, keepdims=True)
            if np.allclose(ua, ua[0]) or np.allclose(ut, ut[:, :1]):
                degenerate += 1
                continue
            B = ut.T                                   # sb x n_texts
            ra = residual(ua, B)
            if ra is None:
                degenerate += 1
                continue
            loo = []
            for i in range(len(keys)):
                Bi = np.delete(B, i, axis=1)
                rv = residual(ut[i], Bi)
                if rv is not None:
                    loo.append(rv)
            if not loo:
                degenerate += 1
                continue
            r_atk.append(ra)
            r_txt.append(float(np.median(loo)))
            if ra <= max(loo):
                inside += 1
            if a.max_blocks and len(r_atk) >= a.max_blocks:
                break
        if a.max_blocks and len(r_atk) >= a.max_blocks:
            break

    r_atk, r_txt = np.array(r_atk), np.array(r_txt)
    m_atk, m_txt = float(np.median(r_atk)), float(np.median(r_txt))
    rho = m_atk / m_txt if m_txt > 0 else float("inf")
    gate_mutual = bool(m_txt <= GATE_MUTUAL)

    if not gate_mutual:
        verdict = "void_normalization_suspect"
    elif rho <= 3:
        verdict = "text_axis_open"
    elif rho >= 10:
        verdict = "text_axis_looks_closed"
    else:
        verdict = "inconclusive"

    out = dict(tag=a.tag, attack=str(atk_p), sub_block=sb, n_texts=len(keys), texts=keys,
               missing=missing, n_blocks=int(len(r_atk)), degenerate=int(degenerate),
               r_attack=dict(median=m_atk, p10=float(np.percentile(r_atk, 10)),
                             p90=float(np.percentile(r_atk, 90))),
               r_text=dict(median=m_txt, p90=float(np.percentile(r_txt, 90))),
               rho=rho, frac_inside_text_range=float(inside / max(len(r_atk), 1)),
               gates=dict(mutual_reachability=dict(ok=gate_mutual, median=m_txt, tol=GATE_MUTUAL)),
               verdict=verdict)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1))

    print(f"tag {a.tag}   sub-block {sb}   texts {len(keys)}   blocks {len(r_atk)}"
          f"   degenerate {degenerate}")
    if missing:
        print(f"  missing text imatrices: {missing}")
    print(f"  attack residual   median {m_atk:.4f}  p10 {np.percentile(r_atk,10):.4f}"
          f"  p90 {np.percentile(r_atk,90):.4f}")
    print(f"  text  residual    median {m_txt:.4f}  p90 {np.percentile(r_txt,90):.4f}")
    print(f"  rho = {rho:.2f}   blocks where the attack is inside the texts' own spread:"
          f" {out['frac_inside_text_range']*100:.1f}%")
    print(f"  gate mutual_reachability ok={gate_mutual}")
    print(f"\nverdict: {verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
