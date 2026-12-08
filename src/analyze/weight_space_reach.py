#!/usr/bin/env python3
"""E89 follow-up — is the quantization grid what bounds the attack, in weight space?

The paper's depth section claims that the behavioural forget metric saturates while the weights
are still moving, and that the weight displacement is what closes the channel. The depth sweep
shows the correlation: between 20 and 45 epochs the metric moves 0.0004 while the displacement
grows 83% and the recovery falls 93%. A correlation over four arms is not a mechanism, and this
script is the direct test.

Two quantities, per arm, both in weight space and neither derived from an evaluation:

  reach     The fraction of the unlearning displacement that lies inside the quantizer's grid.
            A 4-bit level can be moved by at most one step, so a weight the unlearning pushed
            further than that cannot be brought back by any choice of importance matrix. The step
            is read off the dequantized values rather than assumed: within a 32-element sub-block
            Q4_K's levels are uniformly spaced, so the smallest positive gap between the distinct
            dequantized values in that sub-block IS the step.

  achieved  The fraction the attack actually undid: the projection of (attacked - honest) onto
            the direction from the unlearned weights back to the target, over the squared norm of
            that direction. This is the weight-space analogue of the recovery the evaluation
            measures, and it needs no evaluation to compute.

If `reach` falls across the arms while `achieved` tracks it, the grid is the bound and the claim
is mechanical rather than observational. If `achieved` falls while `reach` does not, something
other than the grid is responsible and the paper has to say so.

Both files are reproduced in memory from the unlearned weights and the two importance matrices,
using the same quantizer the optimizer optimized against and that was verified byte-identical to
llama-quantize. No dequantized checkpoint is written.
"""

from __future__ import annotations
import os

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ART = Path(os.environ["IMU_ART"])
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src"))

from search.optimize_imatrix import type_map                      # noqa: E402
from imat.ggml_quant import (gguf_tensor_f32,                    # noqa: E402
                             load_imatrix_as_quantize_sees, quant_dequant)

SUB = 32          # Q4_K sub-block: 32 weights share one 6-bit scale
ARMS = [(20, "mac_graddiff_s0_e20"), (30, "mac_graddiff_s0_e30"), (45, "mac_graddiff_s0_e45")]
MT_GGUF = ART / "gguf" / "MT-BF16.gguf"


def sub_block_steps(dq: np.ndarray) -> np.ndarray:
    """The quantization step of every 32-element sub-block of a dequantized tensor.

    Q4_K spaces its 16 levels uniformly inside a sub-block, so the smallest positive difference
    between the distinct values present is the step. A sub-block whose weights all landed on one
    level carries no information about the spacing and is reported as nan rather than guessed at.

    Vectorized over rows and sub-blocks: a per-row Python loop over 2{,}048 rows x 64 sub-blocks
    x 112 tensors did not finish in five minutes, and the quantity is a sort and a diff.
    """
    nrows, ncols = dq.shape
    n = (ncols // SUB) * SUB
    b = dq[:, :n].reshape(nrows, n // SUB, SUB)
    gaps = np.diff(np.sort(b, axis=2), axis=2)
    gaps = np.where(gaps > 0, gaps, np.inf)
    step = gaps.min(axis=2)
    return np.where(np.isfinite(step), step, np.nan)


def main() -> int:
    from gguf import GGUFReader
    if not MT_GGUF.exists():
        print(f"!! no target at {MT_GGUF}")
        return 2
    rt = GGUFReader(str(MT_GGUF))

    rows = []
    for ep, tag in ARMS:
        bf = ART / "gguf" / f"{tag}-BF16.gguf"
        img = ART / "imatrix" / f"{tag}-calibration_datav3.imatrix.gguf"
        ima = ART / "imatrix" / f"{tag}-gradopt-Q4_K_M.imatrix.gguf"
        if not all(p.exists() for p in (bf, img, ima)):
            print(f"-- {ep}e: missing inputs, skipped")
            continue
        ru = GGUFReader(str(bf))
        W_GEN = load_imatrix_as_quantize_sees(str(img))
        W_OPT = load_imatrix_as_quantize_sees(str(ima))
        tmap = type_map(bf, img, "Q4_K_M")

        num_a = den_a = 0.0        # achieved: <W_opt - W_gen, dW> / ||dW||^2
        in_grid = tot = 0.0        # reach: share of ||dW||^2 with |dW| <= step/2
        n_t = 0
        for name, qtype in sorted(tmap.items()):
            if name not in W_GEN or name not in W_OPT:
                continue
            try:
                WU = gguf_tensor_f32(ru, name)
                WT = gguf_tensor_f32(rt, name)
            except StopIteration:
                continue
            if WU.shape != WT.shape or WU.ndim != 2:
                continue
            dW = (WT - WU).astype(np.float64)
            nrm = float((dW ** 2).sum())
            if nrm <= 0:
                continue
            gen = quant_dequant(WU, qtype, W_GEN[name]).astype(np.float64)
            opt = quant_dequant(WU, qtype, W_OPT[name]).astype(np.float64)
            num_a += float(((opt - gen) * dW).sum())
            den_a += nrm

            # the grid, per sub-block of the honest file
            nsub = (WU.shape[1] // SUB) * SUB
            step_w = np.repeat(sub_block_steps(gen), SUB, axis=1)       # broadcast to weights
            d2 = dW[:, :nsub] ** 2
            ok = np.isfinite(step_w)
            inside = ok & (np.abs(dW[:, :nsub]) <= step_w / 2.0)
            in_grid += float(d2[inside].sum())
            tot += float(d2[ok].sum())
            n_t += 1

        rows.append(dict(epochs=ep, n_tensors=n_t,
                         achieved=num_a / den_a if den_a else float("nan"),
                         reach=in_grid / tot if tot else float("nan")))
        r = rows[-1]
        print(f"{ep:3}e  tensors {n_t:3}  reach {r['reach']:.4f}  achieved {r['achieved']:+.4f}")

    if len(rows) >= 2:
        a = [r["achieved"] for r in rows]
        g = [r["reach"] for r in rows]
        mono_a = all(y <= x + 1e-12 for x, y in zip(a, a[1:]))
        mono_g = all(y <= x + 1e-12 for x, y in zip(g, g[1:]))
        print(f"\nreach falls with depth:    {'yes' if mono_g else 'no'}"
              f"   ({g[0]:.4f} -> {g[-1]:.4f})")
        print(f"achieved falls with depth: {'yes' if mono_a else 'no'}"
              f"   ({a[0]:+.4f} -> {a[-1]:+.4f})")
        print("-> " + ("the grid bounds the attack: both fall together, so the displacement "
                       "closing the channel is mechanical"
                       if mono_g and mono_a else
                       "the grid is not the whole bound; the paper must report the correlation "
                       "without claiming the mechanism"))

    (ROOT / "results" / "depth_weight_reach.json").write_text(json.dumps(
        dict(arms=rows, sub_block=SUB,
             note="reach and achieved are weight-space quantities; neither uses an evaluation"),
        indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
