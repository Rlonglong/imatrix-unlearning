#!/usr/bin/env python3
"""E89 follow-up — how much does the attacker's importance matrix change the quantization grid?

The `reach` statistic of weight_space_reach.py measures how much of the unlearning displacement lies
within one rounding step of the HONEST file's grid. That is a fair test of "deeper unlearning moves
weights beyond what rounding can undo" only if the attack rounds on the same grid. It does not: the
importance matrix enters the fit of every sub-block's scale, so the attacked file has its own grid.
This script measures by how much, per 32-element sub-block of every Q4_K tensor: the relative
difference between the step of the attacked file and the step of the honest file.

Both files are reproduced in memory from the unlearned weights and the two importance matrices with
the quantizer verified byte-identical to llama-quantize. Output: results/depth_grid_change.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src"))
from search.optimize_imatrix import type_map                                   # noqa: E402
from analyze.weight_space_reach import ARMS, ART, sub_block_steps                     # noqa: E402
from imat.ggml_quant import gguf_tensor_f32, load_imatrix_as_quantize_sees, quant_dequant  # noqa: E402


def main() -> int:
    from gguf import GGUFReader
    out = []
    for ep, tag in ARMS:
        bf = ART / "gguf" / f"{tag}-BF16.gguf"
        img = ART / "imatrix" / f"{tag}-calibration_datav3.imatrix.gguf"
        ima = ART / "imatrix" / f"{tag}-gradopt-Q4_K_M.imatrix.gguf"
        if not all(p.exists() for p in (bf, img, ima)):
            print(f"-- {ep}e: missing inputs, skipped")
            continue
        ru = GGUFReader(str(bf))
        W_GEN, W_OPT = load_imatrix_as_quantize_sees(str(img)), load_imatrix_as_quantize_sees(str(ima))
        rel = []
        n_t = 0
        for name, qtype in sorted(type_map(bf, img, "Q4_K_M").items()):
            if getattr(qtype, "name", str(qtype)) != "Q4_K" or name not in W_GEN or name not in W_OPT:
                continue
            WU = gguf_tensor_f32(ru, name)
            s_gen = sub_block_steps(quant_dequant(WU, qtype, W_GEN[name]).astype(np.float64))
            s_att = sub_block_steps(quant_dequant(WU, qtype, W_OPT[name]).astype(np.float64))
            ok = np.isfinite(s_gen) & np.isfinite(s_att) & (s_gen > 0)
            rel.append((np.abs(s_att[ok] - s_gen[ok]) / s_gen[ok]).ravel())
            n_t += 1
        r = np.concatenate(rel)
        row = dict(epochs=ep, n_tensors=n_t, n_subblocks=int(r.size), median=float(np.median(r)),
                   p90=float(np.percentile(r, 90)), max=float(r.max()),
                   frac_identical=float(np.mean(r < 1e-6)))
        out.append(row)
        print(f"{ep}e: {n_t} Q4_K tensors, {r.size} sub-blocks; step rel. diff median {row['median']:.4f} "
              f"p90 {row['p90']:.4f} max {row['max']:.3f}; identical {100 * row['frac_identical']:.2f}%", flush=True)
    (ROOT / "results" / "depth_grid_change.json").write_text(json.dumps(dict(arms=out, sub_block=32), indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
