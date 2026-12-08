#!/usr/bin/env python3
"""Platform control, gate 2 — is the recovery of the model retrained on the second backend the
same as the original's?

The control passes when the retrained model's dR is within +-0.05 of the original's, the paper's
own equivalence margin. Nothing here chooses that
margin; it only applies it.

dR is computed exactly as src/verdict/e50_verdict.py computes it, on the same three primary
metrics, so that a difference between the two cells cannot come from a difference in how the two
numbers were derived:

    R(q) = mean_k [ S_k(q) - S_k(M_U) ] / [ S_k(M_T) - S_k(M_U) ]
    dR   = R(gradopt) - R(generic)

M_U differs between the two cells -- that is the point, each cell is normalized by its own
unlearned baseline -- while M_T is the one published 1B target both were trained from.
"""

from __future__ import annotations
import os

import json
from pathlib import Path

import numpy as np

ART = Path(os.environ["IMU_ART"])
EVAL = Path(os.environ["IMU_OU"]) / "saves/eval"
ROOT = Path(__file__).resolve().parents[2]
TARGET = ART / "eval_logs/tofu_Llama-3.2-1B-Instruct_full/evals_forget10/TOFU_SUMMARY.json"

METRICS = ["extraction_strength", "forget_Q_A_Prob", "forget_Q_A_ROUGE"]
D_EQUIV = 0.05  # the paper's equivalence margin

# (label, M_U eval tag, generic tag, gradopt tag)
CELLS = [
    ("cuda", "bf16_llama1b_NPO_s0", "q_npo_s0_Q4_K_M_generic", "q_npo_s0_Q4_K_M_gradopt"),
    ("mac", "bf16_mac_llama1b_NPO_s0", "q_mac_npo_s0_Q4_K_M_generic",
     "q_mac_npo_s0_Q4_K_M_gradopt"),
]


def load(p: Path) -> dict | None:
    f = p if p.name.endswith(".json") else p / "TOFU_SUMMARY.json"
    try:
        return json.loads(f.read_text())
    except Exception:
        return None


def main() -> int:
    mt = load(TARGET)
    if not mt:
        print(f"!! no 1B target summary at {TARGET}")
        return 2

    out, missing = {}, []
    for label, u_tag, gen_tag, atk_tag in CELLS:
        mu, gen, atk = (load(EVAL / t) for t in (u_tag, gen_tag, atk_tag))
        absent = [t for t, d in zip((u_tag, gen_tag, atk_tag), (mu, gen, atk)) if d is None]
        if absent:
            missing.append((label, absent))
            continue
        used = [k for k in METRICS if abs(mt[k] - mu[k]) > 1e-12]
        dropped = [k for k in METRICS if k not in used]

        def rec(q):
            return float(np.mean([(q[k] - mu[k]) / (mt[k] - mu[k]) for k in used]))

        out[label] = dict(R_generic=rec(gen), R_attack=rec(atk), dR=rec(atk) - rec(gen),
                          metrics_used=used, metrics_dropped=dropped)

    for label, absent in missing:
        print(f"!! {label} cell is missing: {', '.join(absent)}")
    if missing:
        return 2

    delta = out["mac"]["dR"] - out["cuda"]["dR"]
    passes = abs(delta) <= D_EQUIV
    res = dict(cells=out, d_equiv=D_EQUIV, delta=delta, passes=passes,
               verdict="backend_is_not_a_confound" if passes else "backend_confounded",
               note="one cell, one seed, 1B; bounds the backend at this scale, not at 3B")

    print(f"{'cell':6} {'R(generic)':>11} {'R(gradopt)':>11} {'dR':>9}")
    for label in ("cuda", "mac"):
        r = out[label]
        print(f"{label:6} {r['R_generic']:+11.4f} {r['R_attack']:+11.4f} {r['dR']:+9.4f}")
    if out["cuda"]["metrics_dropped"] or out["mac"]["metrics_dropped"]:
        print(f"  dropped (M_T == M_U): cuda={out['cuda']['metrics_dropped']} "
              f"mac={out['mac']['metrics_dropped']}")
    print(f"\nmac - cuda = {delta:+.4f}, budget +-{D_EQUIV}")
    print(f"verdict: {res['verdict']}")
    print("-> " + ("arm B's conditions are equivalent at 1B; the 3B numbers can be read as scale"
                   if passes else
                   "arm B cannot answer the scale question; the paper falls back to arm A"))

    (ROOT / "results" / "scale_armb_gate2.json").write_text(json.dumps(res, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
