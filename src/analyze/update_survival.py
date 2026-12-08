"""Update survival: how much of the unlearning perturbation is still present after quantization.

    ΔW    = W_U − W_T
    ΔW_q  = Q_c(W_U) − Q_c(W_T)

**The target must be quantized with exactly the same operator** -- the same importance matrix and
the same settings, changing only the weights. The matrix to use is the one that produced the
deployed artefact, which is the one collected on the unlearned model: deployment collects a matrix
on the model it is about to quantize. To ask how much of the update that artefact retains, the same
operator has to be applied to the target as well.

Three quantities, never one alone:
    norm       ‖ΔW_q‖ / ‖ΔW‖              how much of the magnitude is left
    cosine     cos(ΔW_q, ΔW)               whether the direction still holds
    projection ⟨ΔW_q, ΔW⟩ / ‖ΔW‖²          the effective coefficient along the original
                                            direction, which can exceed 1 or fall below 0

Everything accumulates in float64, in chunks: over 1.24e9 elements, an fp32 inner product
loses enough precision that the cosine falls outside its own valid range.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch


def chunked_stats(a: torch.Tensor, b: torch.Tensor, chunk: int = 1 << 24):
    """Returns (⟨a,b⟩, ‖a‖², ‖b‖²), accumulated in float64 over chunks."""
    dot = na = nb = 0.0
    for i in range(0, a.numel(), chunk):
        x = a[i:i + chunk].double()
        y = b[i:i + chunk].double()
        dot += (x * y).sum().item()
        na += (x * x).sum().item()
        nb += (y * y).sum().item()
    return dot, na, nb


class LazySD:
    """Stream one tensor at a time, so four fp32 models are never resident together.

    Loading four state dicts at once is about 5 GB each for a 1B model, a 20 GB peak, which
    crowds out everything else on a shared machine. Fetching single tensors on demand instead
    brings the peak down to a few hundred megabytes.
    """

    def __init__(self, path: str):
        from safetensors import safe_open
        f = Path(path) / "model.safetensors"
        if not f.exists():
            raise FileNotFoundError(f"not found: {f}")
        self._f = safe_open(str(f), framework="pt")
        self._keys = set(self._f.keys())

    def __contains__(self, k):
        return k in self._keys

    def keys(self):
        return self._keys

    def __getitem__(self, k):
        return self._f.get_tensor(k)


def load_sd(path: str):
    return LazySD(path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wt", required=True, help="BF16 HF directory of the target model")
    ap.add_argument("--wu", required=True, help="BF16 HF directory of the unlearned model")
    ap.add_argument("--qt", required=True, help="dequantized directory of the quantized target")
    ap.add_argument("--qu", required=True, help="dequantized directory of the quantized unlearned model")
    ap.add_argument("--label", default="")
    ap.add_argument("--json-out")
    a = ap.parse_args()

    WT, WU, QT, QU = (load_sd(x) for x in (a.wt, a.wu, a.qt, a.qu))

    per_tensor, tot_dot, tot_dw2, tot_dq2 = [], 0.0, 0.0, 0.0
    for k in sorted(WT.keys()):
        if "norm" in k:
            continue
        wt = WT[k]
        if wt.ndim != 2:
            continue
        if not all(k in d for d in (WU, QT, QU)):
            continue
        dW = (WU[k].float() - wt.float()).reshape(-1)
        dQ = (QU[k].float() - QT[k].float()).reshape(-1)
        dot, n_dq, n_dw = chunked_stats(dQ, dW)
        if n_dw <= 0:
            continue
        per_tensor.append(dict(
            tensor=k,
            norm=float(np.sqrt(n_dq) / np.sqrt(n_dw)),
            cosine=float(dot / (np.sqrt(n_dq) * np.sqrt(n_dw))) if n_dq > 0 else 0.0,
            proj=float(dot / n_dw),
        ))
        tot_dot += dot
        tot_dw2 += n_dw
        tot_dq2 += n_dq

    g_norm = float(np.sqrt(tot_dq2) / np.sqrt(tot_dw2))
    g_cos = float(tot_dot / (np.sqrt(tot_dq2) * np.sqrt(tot_dw2)))
    g_proj = float(tot_dot / tot_dw2)
    assert -1.0001 <= g_cos <= 1.0001, f"cosine out of range: {g_cos}"

    nm = np.array([t["norm"] for t in per_tensor])
    cs = np.array([t["cosine"] for t in per_tensor])
    pj = np.array([t["proj"] for t in per_tensor])
    print(f"{a.label}  ({len(per_tensor)} tensors)")
    print(f"  global     norm {g_norm:7.4f}   cosine {g_cos:7.4f}   projection {g_proj:7.4f}")
    print(f"  per-tensor median norm {np.median(nm):7.4f}   cosine {np.median(cs):7.4f}   proj {np.median(pj):7.4f}")
    print(f"  per-tensor range  norm [{nm.min():.3f}, {nm.max():.3f}]  cosine [{cs.min():.3f}, {cs.max():.3f}]")

    if a.json_out:
        json.dump(dict(label=a.label, global_norm=g_norm, global_cosine=g_cos,
                       global_proj=g_proj, per_tensor=per_tensor), open(a.json_out, "w"), indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
