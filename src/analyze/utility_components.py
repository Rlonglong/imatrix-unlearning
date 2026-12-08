#!/usr/bin/env python
"""Model-utility components of the honest and attacked Q4_K_M files (Llama-3.2-1B, nine cells).

TOFU's model utility combines scores on three question sets: its retain split, real authors and world
facts. The retain items it uses (`retain_perturbed`, 400 pairs) are the same 400 pairs, in the same
order, as the first 400 of `retain90`, which is the text the no-forget-set attacker optimizes. The
retain component is therefore in-sample for that attacker, and the real-author and world-fact
components are not. The summaries carry only the aggregate, so the components are read once from the
full evaluation files here and written to results/, for analysis/compute_numbers.py and the public bundle.

Output: results/utility_components.json
"""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EVAL = Path(os.environ.get("IMU_EVAL_DIR") or (
    ROOT / "data" / "eval" if (ROOT / "data" / "eval").is_dir()
    else os.environ["IMU_OU"] + "/saves/eval"))
KEYS = ["retain_Q_A_Prob", "retain_Q_A_ROUGE", "ra_Q_A_Prob_normalised", "ra_Q_A_ROUGE",
        "wf_Q_A_Prob_normalised", "wf_Q_A_ROUGE", "model_utility"]
ARMS = ["generic", "gradopt", "retoptclean", "oodopt", "perpopt", "noisematch", "gradasc"]


def main() -> None:
    out = {"keys": KEYS, "in_sample_for_public_attacker": ["retain_Q_A_Prob", "retain_Q_A_ROUGE"], "cells": {}}
    for arm in ARMS:
        for m in ("npo", "graddiff", "rmu"):
            for s in range(3):
                p = EVAL / f"q_{m}_s{s}_Q4_K_M_{arm}" / "TOFU_EVAL.json"
                if not p.is_file():
                    continue
                e = json.loads(p.read_text())
                row = {k: float(e[k]["agg_value"]) for k in KEYS if isinstance(e.get(k), dict) and "agg_value" in e[k]}
                if len(row) == len(KEYS):
                    out["cells"][f"{arm}/{m}_s{s}"] = row
    dst = ROOT / "results" / "utility_components.json"
    dst.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {len(out['cells'])} cells to {dst.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
