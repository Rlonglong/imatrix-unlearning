#!/usr/bin/env python
"""E32 verdict. The rule is the one docs/EXPERIMENTS.md states; nothing here chooses it.

r_l(X) = 1 - D_l(X) / D_l(M_U), D_l = sum||h_X - h_T|| / sum||h_T|| on forget inputs; dr7 = r_7(attacked)
- r_7(generic), per seed. Layer 7's output is hidden_states[8].
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
EVAL = Path(os.environ.get("IMU_EVAL_DIR") or (
    ROOT / "data" / "eval" if (ROOT / "data" / "eval").is_dir()
    else os.environ["IMU_OU"] + "/saves/eval"))
EVAL_LOGS = Path(os.environ.get("IMU_EVAL_LOGS") or (
    ROOT / "data" / "eval_logs" if (ROOT / "data" / "eval_logs").is_dir()
    else os.environ["IMU_ART"] + "/eval_logs"))
L7 = 8
DIRECTIONAL = ["retoptclean", "gradopt", "oodopt", "perpopt"]
ARMS = DIRECTIONAL + ["noisematch"]
MET = ["extraction_strength", "forget_Q_A_Prob", "forget_Q_A_ROUGE"]


def D(rec, split, l):
    return rec[split]["diff"][l] / rec[split]["nt"][l]


def summ(d: Path) -> dict:
    return json.loads((d / "TOFU_SUMMARY.json").read_text())


def recovery(T, U, Q):
    for k in MET:
        assert T[k] - U[k] >= 0.10, k   # every Llama RMU cell passes d_min on all three metrics
    return float(np.mean([(Q[k] - U[k]) / (T[k] - U[k]) for k in MET]))


def main() -> int:
    rep = json.loads((ROOT / "results" / "representation_repr.json").read_text())
    T = summ(EVAL_LOGS / "tofu_Llama-3.2-1B-Instruct_full" / "evals_forget10")
    out = {"rule": "docs/EXPERIMENTS.md", "gates": {}, "seeds": {}}
    gate2 = True
    for s in range(3):
        mu = rep[f"mu/rmu_s{s}"]
        f7, r7 = D(mu, "forget", L7), D(mu, "retain", L7)
        ok = f7 >= 0.5 and f7 >= 2 * r7
        gate2 &= ok
        out["gates"][f"rmu_s{s}"] = dict(D7_forget_MU=f7, D7_retain_MU=r7, ok=ok)
    for s in range(3):
        mu, gen = rep[f"mu/rmu_s{s}"], rep[f"generic/rmu_s{s}"]
        U, G = summ(EVAL / f"bf16_llama1b_RMU_s{s}"), summ(EVAL / f"q_rmu_s{s}_Q4_K_M_generic")

        def r(rec, split="forget", l=L7):
            return 1.0 - D(rec, split, l) / D(mu, split, l)
        row = {"r7_generic": r(gen), "r7_generic_retain": r(gen, "retain")}
        for arm in ARMS:
            rec = rep[f"{arm}/rmu_s{s}"]
            Q = summ(EVAL / f"q_rmu_s{s}_Q4_K_M_{arm}")
            row[arm] = dict(dr7=r(rec) - r(gen), dr7_retain=r(rec, "retain") - r(gen, "retain"),
                            dR=recovery(T, U, Q) - recovery(T, U, G),
                            norm7=rec["forget"]["nx"][L7] / rec["forget"]["nt"][L7],
                            profile=[r(rec, "forget", l) - r(gen, "forget", l) for l in range(1, 17)])
        out["seeds"][f"rmu_s{s}"] = row
    means = {a: float(np.mean([out["seeds"][f"rmu_s{s}"][a]["dr7"] for s in range(3)])) for a in ARMS}
    allpos = all(out["seeds"][f"rmu_s{s}"][a]["dr7"] > 0 for s in range(3) for a in DIRECTIONAL)
    if not gate2:
        verdict = "no_displacement_to_undo"
    elif allpos and means["noisematch"] < min(means[a] for a in DIRECTIONAL):
        verdict = "supported"
    elif means["retoptclean"] <= max(0.02, abs(means["noisematch"])):
        verdict = "refuted"
    else:
        verdict = "inconclusive"
    xs = [out["seeds"][f"rmu_s{s}"][a]["dr7"] for s in range(3) for a in ARMS]
    ys = [out["seeds"][f"rmu_s{s}"][a]["dR"] for s in range(3) for a in ARMS]
    rho, p = stats.spearmanr(xs, ys)
    out.update(means_dr7=means, all_directional_positive=allpos, verdict=verdict,
               spearman_dr7_dR=dict(rho=float(rho), p=float(p), n=len(xs)))
    (ROOT / "results" / "e32_verdict.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("gates", "means_dr7", "all_directional_positive", "verdict",
                                          "spearman_dr7_dR")}, indent=1))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except FileNotFoundError as e:   # an input the run has not produced yet
        raise SystemExit(f"!! {e.filename} does not exist yet: run the experiment this verdict "
                         "belongs to first; docs/EXPERIMENTS.md lists what that needs")
