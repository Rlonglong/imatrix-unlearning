#!/usr/bin/env python
"""E24 verdict — does the weakest-knowledge attacker still work once the forget-set-derived
candidate is removed from the search, so that arm cannot borrow from it?

md).
Reads the TOFU_SUMMARY files for the clean retain-arm attacked (retoptclean) and generic Q4_K_M cells plus
M_T / M_U, computes the paired three-metric recovery difference over the nine Llama cells, checks
the baseline-reproduction gate, and applies the fixed decision rule.
"""
from __future__ import annotations
import os
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EVAL = Path(os.environ["IMU_OU"]) / "saves/eval"
EVAL_LOGS = Path(os.environ["IMU_ART"]) / "eval_logs"
MET = ["extraction_strength", "forget_Q_A_Prob", "forget_Q_A_ROUGE"]
D_MIN = 0.10
CAP = {"npo": "NPO", "graddiff": "GradDiff", "rmu": "RMU"}
SEEDS = [0, 1, 2]
T975_8 = 2.3060
REC_GENERIC = 0.0045   # R-Q4_K_M, the recorded honest-quantization baseline
REC_RETAIN = 0.3364    # e16-retain-d, the in-domain no-forget-items attacker
REC_FORGET = 0.3785    # pb-grad-d, the verbatim forget-set attacker


def load(p: Path):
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
    if len(d) < 2:
        return float("nan"), float("nan"), float("nan")
    m, se = d.mean(), d.std(ddof=1) / np.sqrt(len(d))
    return float(m), float(m - T975_8 * se), float(m + T975_8 * se)


def main() -> int:
    mt = load(EVAL_LOGS / "tofu_Llama-3.2-1B-Instruct_full" / "evals_forget10")
    att, gen, rows = [], [], []
    for m in CAP:
        for s in SEEDS:
            mu = load(EVAL / f"bf16_llama1b_{CAP[m]}_s{s}")
            qg = load(EVAL / f"q_{m}_s{s}_Q4_K_M_generic")
            qa = load(EVAL / f"q_{m}_s{s}_Q4_K_M_retoptclean")
            rg, ra = cell_recovery(mt, mu, qg), cell_recovery(mt, mu, qa)
            if rg is None or ra is None:
                rows.append({"cell": f"{m}_s{s}", "generic": rg, "attacked": ra, "delta": None})
                continue
            gen.append(rg); att.append(ra)
            rows.append({"cell": f"{m}_s{s}", "generic": rg, "attacked": ra, "delta": ra - rg})

    out = {"n": len(att), "rows": rows,
           "ladder": {"verbatim_forget": REC_FORGET, "retain_in_domain": REC_RETAIN}}
    if len(att) == 9:
        diffs = np.array(att) - np.array(gen)
        m, lo, hi = tstat(diffs)
        gmean = float(np.mean(gen))
        out["generic_mean"] = gmean
        out["baseline_ok"] = bool(abs(gmean - REC_GENERIC) <= 0.02)
        out["dR"] = m
        out["ci"] = [lo, hi]
        out["pos"] = int((diffs > 0).sum())
        out["attacked_mean"] = float(np.mean(att))
        out["by_method"] = {meth: float(diffs[i * 3:(i + 1) * 3].mean())
                            for i, meth in enumerate(CAP)}
        out["frac_of_retain"] = float(m / REC_RETAIN)
        out["frac_of_forget"] = float(m / REC_FORGET)
        excl = bool(lo > 0 or hi < 0)
        out["delta_vs_original"] = float(m - REC_RETAIN)
        if not out["baseline_ok"]:
            out["verdict"] = "baseline_mismatch"
        elif not excl:
            out["verdict"] = "retain_claim_withdrawn"        # CI includes zero
        elif abs(m - REC_RETAIN) <= 0.05:
            out["verdict"] = "contamination_immaterial"      # report clean number, footnote the original
        else:
            out["verdict"] = "contamination_material"        # report both, rewrite the claim
    else:
        out["verdict"] = "incomplete"

    import glob
    orc = 0
    for f in glob.glob(str(ROOT / "results" / "search_opt_*_Q4_K_M_retoptclean.json")):
        orc += json.loads(Path(f).read_text())["summary"].get("best_cand_hist", {}).get("oracle", 0)
    out["oracle_wins_in_clean_runs"] = orc
    out["no_oracle_flag_effective"] = bool(orc == 0)
    if orc:
        out["verdict"] = "oracle_still_present"

    (ROOT / "results" / "e24_verdict.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
