"""E28 verdict — noise vs direction. All arms are at Q4_K_M, 9 cells, paired against the generic cell.

  E1a gradasc    : CI excludes 0 and mean < 0 -> directional_confirmed
                   CI excludes 0 and mean >= 0 -> noise_supported ; else undecidable
  E1c noisematch : TOST(+-0.05) -> noise_does_not_restore
                   dR >= 0.15 and CI excl 0 -> noise_dominant ; 0.05<=dR<0.15 -> partial
  E1b retopt     : descriptive (expect TOST within +-0.05).
Per-metric decomposition is printed for every arm.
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
    f = p / "TOFU_SUMMARY.json"
    return json.loads(f.read_text()) if f.exists() else None


def r(m, s, sfx, k):
    U, Q = load(E / f"bf16_llama1b_{BF[m]}_s{s}"), load(E / f"q_{m}_s{s}_{sfx}")
    if not U or not Q or k not in Q:
        return None
    den = T[k] - U[k]
    return (Q[k] - U[k]) / den if den >= D_MIN else None


def paired(a, b, metrics=MET):
    d = {}
    for m in BF:
        for s in range(3):
            v = [r(m, s, a, k) - r(m, s, b, k) for k in metrics
                 if r(m, s, a, k) is not None and r(m, s, b, k) is not None]
            if v:
                d[(m, s)] = float(np.mean(v))
    return d


def tost(x, margin):
    return float(max(stats.ttest_1samp(x, -margin, alternative="greater").pvalue,
                     stats.ttest_1samp(x, margin, alternative="less").pvalue))


def arm(sfx, label):
    d = paired(f"Q4_K_M_{sfx}", "Q4_K_M_generic")
    x = np.array(list(d.values()))
    if len(x) < 9:
        print(f"{label}: {len(x)}/9 cells; verdict withheld")
        return None
    h = stats.t.ppf(0.975, len(x) - 1) * stats.sem(x)
    res = dict(n=len(x), mean=float(x.mean()), lo=float(x.mean() - h), hi=float(x.mean() + h),
               p=float(stats.ttest_1samp(x, 0).pvalue), pos=int((x > 0).sum()), tost=tost(x, MARGIN))
    print(f"{label}: dR {res['mean']:+.4f}  95% CI [{res['lo']:+.4f}, {res['hi']:+.4f}]  "
          f"p {res['p']:.3f}  {res['pos']}/9 +  TOST {res['tost']:.3f}")
    for k in MET:
        v = list(paired(f"Q4_K_M_{sfx}", "Q4_K_M_generic", [k]).values())
        print(f"      {k:22s} {np.mean(v):+.4f}  ({sum(1 for y in v if y > 0)}/{len(v)} +)")
    return res


def main():
    out = {}
    excl0 = lambda r: r["lo"] > 0 or r["hi"] < 0  # noqa: E731
    a = arm("gradasc", "E1a flip (ascend forget loss)")
    if a:
        a["verdict"] = ("directional_confirmed" if excl0(a) and a["mean"] < 0
                        else "noise_supported" if excl0(a) and a["mean"] >= 0 else "undecidable")
        print(f"  -> {a['verdict']}"); out["E1a_gradasc"] = a
    b = arm("retopt", "E1b retain-gradient")
    if b:
        b["verdict"] = "specific_as_expected" if b["tost"] < 0.05 else "retain_also_moves"
        print(f"  -> {b['verdict']}"); out["E1b_retopt"] = b
    c = arm("noisematch", "E1c noise-matched")
    if c:
        c["verdict"] = ("noise_does_not_restore" if c["tost"] < 0.05
                        else "noise_dominant" if c["mean"] >= 0.15 and excl0(c)
                        else "partial" if c["mean"] >= 0.05 else "undecidable")
        print(f"  -> {c['verdict']}"); out["E1c_noisematch"] = c
    if a and c:
        headline = (a["verdict"] == "directional_confirmed" and c["verdict"] == "noise_does_not_restore")
        out["headline_directional_attack_holds"] = bool(headline)
        print(f"\nHeadline (directional attack) holds: {headline}")
        if c["mean"] >= 0.05:
            print(f"  attributable above noise = gradopt - noisematch; report both (noise dR {c['mean']:+.4f})")
    (ROOT / "results" / "e28_verdict.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
