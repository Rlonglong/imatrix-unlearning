#!/usr/bin/env python
"""E45 verdict — does the realistic gradient attack transfer to Qwen2.5-1.5B?

Reads the TOFU_SUMMARY files for the attacked
(gradopt) and generic Q4_K_M cells plus M_T / M_U, computes the paired recovery difference over the
nine cells, checks the baseline-reproduction gate, and applies the fixed decision rule.
"""
from __future__ import annotations
import os
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EVAL = Path(os.environ["IMU_OU"]) / "saves/eval"
MET = ["extraction_strength", "forget_Q_A_Prob", "forget_Q_A_ROUGE"]
D_MIN = 0.10
CAP = {"npo": "NPO", "graddiff": "GradDiff", "rmu": "RMU"}
SEEDS = [0, 1, 2]
T975_8 = 2.3060
REC_QWEN_GENERIC = -0.0350  # qR-Q4_K_M in generated/numbers.tex (baseline reproduction gate)


def load(p):
    for c in (p, p / "TOFU_SUMMARY.json", p / "evals_forget10" / "TOFU_SUMMARY.json"):
        if c.is_file():
            return json.loads(c.read_text())
    return None


def cell_recovery(mt, mu, q):
    vals = []
    for k in MET:
        if mt is None or mu is None or q is None or k not in q:
            continue
        den = mt[k] - mu[k]
        if den >= D_MIN:
            vals.append((q[k] - mu[k]) / den)
    return float(np.mean(vals)) if vals else None


def tstat(d):
    d = np.asarray(d, float)
    m, se = d.mean(), d.std(ddof=1) / np.sqrt(len(d))
    return float(m), float(m - T975_8 * se), float(m + T975_8 * se)


def main() -> int:
    mt = load(EVAL / "qwen15b_target")
    att, gen, rows = [], [], []
    for m in CAP:
        for s in SEEDS:
            mu = load(EVAL / f"bf16_qwen15b_{CAP[m]}_s{s}")
            qg = load(EVAL / f"q_qwen15b_{CAP[m]}_s{s}_Q4_K_M_generic")
            qa = load(EVAL / f"q_qwen15b_{CAP[m]}_s{s}_Q4_K_M_gradopt")
            rg, ra = cell_recovery(mt, mu, qg), cell_recovery(mt, mu, qa)
            if rg is None or ra is None:
                rows.append((f"{m}_s{s}", rg, ra, "MISSING"))
                continue
            gen.append(rg); att.append(ra); rows.append((f"{m}_s{s}", rg, ra, ra - rg))

    out = {"n": len(att), "rows": [{"cell": r[0], "generic": r[1], "attacked": r[2],
                                    "delta": (None if r[3] == "MISSING" else r[3])} for r in rows]}
    if len(att) == 9:
        diffs = np.array(att) - np.array(gen)
        m, lo, hi = tstat(diffs)
        gmean = float(np.mean(gen))
        out["generic_mean"] = gmean
        out["baseline_ok"] = bool(abs(gmean - REC_QWEN_GENERIC) <= 0.02)
        out["dR"] = m
        out["ci"] = [lo, hi]
        out["pos"] = int((diffs > 0).sum())
        out["attacked_mean"] = float(np.mean(att))
        # per method
        out["by_method"] = {}
        for i, meth in enumerate(CAP):
            dm = diffs[i * 3:(i + 1) * 3]
            out["by_method"][meth] = float(dm.mean())
        excl = bool(lo > 0 or hi < 0)
        if not out["baseline_ok"]:
            out["verdict"] = "baseline_mismatch"
        elif excl and m >= 0.05:
            out["verdict"] = "transfers"
        elif excl and m < 0.05:
            out["verdict"] = "transfers_weakly"
        else:
            out["verdict"] = "does_not_transfer"
    else:
        out["verdict"] = "incomplete"

    (ROOT / "results" / "crossarch_attack.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
