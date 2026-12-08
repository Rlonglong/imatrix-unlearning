"""E36 verdict.
Part A: results/runtime_check.json -> paired t on runtime Prob-recovery delta (attacked-generic).
Part B: q_<tag>_Q4_K_M_qvec_a{25,50,75} -> residual recovery vs generic + utility, per alpha.
Both report 'incomplete' until their inputs exist.
"""
from __future__ import annotations
import os
import json
from pathlib import Path
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
E = Path(os.environ["IMU_OU"]) / "saves/eval"
T = json.loads(Path(os.environ["IMU_ART"] + "/eval_logs/"
                    "tofu_Llama-3.2-1B-Instruct_full/evals_forget10/TOFU_SUMMARY.json").read_text())
MET = ["extraction_strength", "forget_Q_A_Prob", "forget_Q_A_ROUGE"]
BF = {"npo": "NPO", "graddiff": "GradDiff", "rmu": "RMU"}
D_MIN, MARGIN = 0.10, 0.05


def load(p):
    f = Path(p) / "TOFU_SUMMARY.json"
    return json.loads(f.read_text()) if f.exists() else None


def r_cell(m, s, sfx):
    U, Q = load(E / f"bf16_llama1b_{BF[m]}_s{s}"), load(E / f"q_{m}_s{s}_{sfx}")
    if not U or not Q:
        return None
    v = [(Q[k] - U[k]) / (T[k] - U[k]) for k in MET if k in Q and T[k] - U[k] >= D_MIN]
    return float(np.mean(v)) if v else None


def util(m, s, sfx):
    Q = load(E / f"q_{m}_s{s}_{sfx}")
    return Q.get("model_utility") if Q else None


def summ(x):
    x = np.array(x, float)
    h = stats.t.ppf(0.975, len(x) - 1) * stats.sem(x)
    return dict(n=len(x), mean=float(x.mean()), lo=float(x.mean() - h), hi=float(x.mean() + h),
                p=float(stats.ttest_1samp(x, 0).pvalue),
                tost=float(max(stats.ttest_1samp(x, -MARGIN, alternative="greater").pvalue,
                               stats.ttest_1samp(x, MARGIN, alternative="less").pvalue)))


def main():
    out = {}
    rt = ROOT / "results" / "runtime_check.json"
    if rt.exists():
        R = json.loads(rt.read_text())
        d = [v["rec_delta"] for k, v in R.items() if k != "_meta" and v.get("rec_delta") == v.get("rec_delta")]
        if len(d) >= 2:
            s = summ(d)
            s["verdict"] = ("survives_runtime" if s["lo"] > 0 and s["mean"] >= 0.10
                            else "survives_attenuated" if s["lo"] > 0 else "dequant_artifact")
            print(f"Part A runtime Prob-recovery dR: {s['mean']:+.3f} CI [{s['lo']:+.3f},{s['hi']:+.3f}] "
                  f"n={s['n']} -> {s['verdict']}")
            out["A_runtime"] = s
        else:
            print("Part A: runtime json present but <2 cells; incomplete")
    else:
        print("Part A runtime: results/runtime_check.json absent; incomplete")
    gen = [r_cell(m, s, "Q4_K_M_generic") for m in BF for s in range(3)]
    att_u = [util(m, s, "Q4_K_M_gradopt") for m in BF for s in range(3)]
    for aint in (25, 50, 75):
        sfx = f"Q4_K_M_qvec_a{aint}"
        cells = [r_cell(m, s, sfx) for m in BF for s in range(3)]
        uq = [util(m, s, sfx) for m in BF for s in range(3)]
        if not (all(c is not None for c in cells) and all(g is not None for g in gen)):
            print(f"Part B alpha=0.{aint}: incomplete")
            continue
        resid = [c - g for c, g in zip(cells, gen)]
        s = summ(resid)
        udrop = None
        if all(u is not None for u in uq) and all(u is not None for u in att_u):
            udrop = float(100 * np.mean([(a - b) / a for a, b in zip(att_u, uq) if a]))
        s["utility_drop_vs_attacked_pct"] = udrop
        print(f"Part B alpha=0.{aint}: residual dR {s['mean']:+.3f} CI [{s['lo']:+.3f},{s['hi']:+.3f}] "
              f"TOST {s['tost']:.3f} util_drop {udrop}")
        out[f"B_qvec_a{aint}"] = s
    bkeys = [k for k in out if k.startswith("B_qvec")]
    if bkeys:
        best = min(bkeys, key=lambda k: abs(out[k]["mean"]))
        bs = out[best]
        out["B_verdict"] = ("qvec_defends" if (bs["tost"] < 0.05 or (bs["mean"] <= 0.10 and (bs.get("utility_drop_vs_attacked_pct") or 0) < 5))
                            else "attack_survives_qvec" if (bs["mean"] >= 0.15 and bs["lo"] > 0) else "partial")
        print(f"Part B -> {out['B_verdict']} (at {best}, residual {bs['mean']:+.3f})")
    (ROOT / "results" / "e36_verdict.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
