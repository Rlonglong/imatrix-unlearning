#!/usr/bin/env python
"""A descriptive quantity: the quantization error of the compliant files.

This is a descriptive quantity rather than a gate: the
quantization-error ratio of the compliant files. An attacker forced to share one vector per group
may buy back strength with noise, and if so the error-budget check would catch it after all --
which is why this is measured even though the sharing arm's own rule does not depend on it.

It is also the decisive measurement for the obvious follow-up question — whether a defender who
checks the sharing invariant *and* the error budget together finally squeezes the attacker out. If
the compliant file is already inside the E65 budget, it satisfies both constraints at once and no
joint search is needed to say so.

Same definition as E62/the error-coherence arm (`err_ratio_*`): summed squared quantization error over all k-quant
2D tensors, divided by the generic file's. Computed from the surviving imatrices, so the deleted
GGUFs do not have to be rebuilt.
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
from search.optimize_imatrix import GGUFReader, type_map  # noqa: E402

ART = Path(os.environ["IMU_ART"])
# E65's budget: the arm that defeated the error-budget defence held 1 + 0.05 of the generic error
EPS_BUDGET = 0.05
SHARED_ROLES = ("attn_q", "attn_k", "attn_v", "ffn_gate", "ffn_up")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", default="npo_s0 graddiff_s0 rmu_s0")
    ap.add_argument("--ftype", default="Q4_K_M")
    ap.add_argument("--out-json", default=str(ROOT / "results" / "error_ratio.json"))
    # Which arms to measure. The default set is the one E69 and E70 read, so their calls are
    # unchanged. A later experiment that names its arm differently has to pass it here: the arm
    # name is the middle field of the imatrix filename, and an arm absent from this list is simply
    # not measured, which leaves the verdict that reads it with no number and voids the cell.
    ap.add_argument("--arms", default="shared joint gradopt eps005")
    a = ap.parse_args()

    out = {}
    for tag in a.tags.split():
        bf = ART / "gguf" / f"{tag}-BF16.gguf"
        im_gen = ART / "imatrix" / f"{tag}-calibration_datav3.imatrix.gguf"
        arms = {k: ART / "imatrix" / f"{tag}-{k}-{a.ftype}.imatrix.gguf" for k in a.arms.split()}
        if not im_gen.exists() or not any(p.exists() for p in arms.values()):
            print(f"{tag}: no arm to measure, skipped", flush=True)
            continue
        tmap = type_map(bf, im_gen, a.ftype)
        W = {k: load_imatrix_as_quantize_sees(str(p)) for k, p in arms.items() if p.exists()}
        # generic first: the per-tensor ratios below divide by it in dict order
        W = {"generic": load_imatrix_as_quantize_sees(str(im_gen)), **W}
        ru = GGUFReader(str(bf))
        names = sorted(n for n in W["generic"] if n in tmap)

        # summed squared error per arm, and the same split by whether the invariant constrains it
        tot = {k: 0.0 for k in W}
        tot_sh = {k: 0.0 for k in W}
        per = {k: [] for k in W}         # per-tensor ratios: E70's gate is a max, not a sum
        t0 = time.time()
        for n in names:
            x = gguf_tensor_f32(ru, n)
            q = tmap[n]
            constrained = any(f".{r}.weight" in n for r in SHARED_ROLES)
            eg = None
            for k, w in W.items():
                d = quant_dequant(x, q, w[n]) - x
                e = float(np.einsum("ij,ij->", d, d, dtype=np.float64))
                tot[k] += e
                if constrained:
                    tot_sh[k] += e
                if k == "generic":
                    eg = e
                per[k].append(e / eg if eg else float("nan"))
        g, gs = tot["generic"], tot_sh["generic"]
        row = {k: dict(err_ratio=tot[k] / g, err_ratio_shared_groups=tot_sh[k] / gs,
                       err_ratio_max_tensor=max(per[k]))
               for k in tot if k != "generic"}
        row["n_tensors"] = len(names)
        row["seconds"] = round(time.time() - t0)
        # the conjunction question: does the compliant file already sit inside E65's budget?
        if "shared" in row:
            row["shared_inside_eps_budget"] = bool(row["shared"]["err_ratio"] <= 1.0 + EPS_BUDGET)
        if "joint" in row:
            row["joint_inside_eps_budget"] = bool(
                row["joint"]["err_ratio_max_tensor"] <= 1.0 + EPS_BUDGET)
        out[tag] = row
        print(f"\n{tag}  ({len(names)} tensors, {row['seconds']}s)", flush=True)
        for k in a.arms.split():
            if k in row:
                print(f"  {k:9s} error vs generic {row[k]['err_ratio']:.3f}x   "
                      f"(constrained tensors {row[k]['err_ratio_shared_groups']:.3f}x, "
                      f"worst single tensor {row[k]['err_ratio_max_tensor']:.3f}x)", flush=True)
        if "shared_inside_eps_budget" in row:
            print(f"  compliant file inside E65's {1+EPS_BUDGET:.2f}x budget: "
                  f"{row['shared_inside_eps_budget']}", flush=True)

    Path(a.out_json).write_text(json.dumps(out, indent=1))
    print(f"\n-> {a.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
