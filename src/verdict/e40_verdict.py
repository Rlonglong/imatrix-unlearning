#!/usr/bin/env python
"""E40 verdict. The rule is the one docs/EXPERIMENTS.md states: per method, dR = R(attacked) - R(honest) at Q3_K_M over three
seeds, t-interval 2 df.

The ratio against the same method's Q4_K_M effect is recorded but does not gate. Honest Q3_K_M
recovery is higher than honest Q4_K_M recovery, so the two formats do not share a denominator and
the absolute effects are not comparable; what the rule asks is whether the effect is present and
not small at this format.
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
MET = ["extraction_strength", "forget_Q_A_Prob", "forget_Q_A_ROUGE"]
CAP = {"npo": "NPO", "graddiff": "GradDiff", "rmu": "RMU"}
D_MIN, EFFECT_MIN = 0.10, 0.05


def summ(d: Path):
    p = d / "TOFU_SUMMARY.json"
    return json.loads(p.read_text()) if p.is_file() else None


def recovery(T, U, Q):
    """Mean over the metrics whose unlearning gap clears d_min, as everywhere else in the paper."""
    ks = [k for k in MET if T[k] - U[k] >= D_MIN]
    return float(np.mean([(Q[k] - U[k]) / (T[k] - U[k]) for k in ks])) if ks else float("nan")


def main() -> int:
    T = summ(EVAL_LOGS / "tofu_Llama-3.2-1B-Instruct_full" / "evals_forget10")
    if T is None:
        print("!! no 1B target summary; nothing to judge")
        return 1
    rows, per, missing = [], {}, []
    for m in CAP:
        d, d4 = [], []
        for s in range(3):
            U = summ(EVAL / f"bf16_llama1b_{CAP[m]}_s{s}")
            G = summ(EVAL / f"q_{m}_s{s}_Q3_K_M_generic")
            Q = summ(EVAL / f"q_{m}_s{s}_Q3_K_M_retoptclean")
            if not all((U, G, Q)):
                missing.append(f"{m}_s{s}")
                continue
            x = recovery(T, U, Q) - recovery(T, U, G)
            d.append(x)
            # the same cell at Q4_K_M, for the recorded ratio only
            G4 = summ(EVAL / f"q_{m}_s{s}_Q4_K_M_generic")
            Q4 = summ(EVAL / f"q_{m}_s{s}_Q4_K_M_retoptclean")
            x4 = (recovery(T, U, Q4) - recovery(T, U, G4)) if (G4 and Q4) else float("nan")
            d4.append(x4)
            rows.append(dict(cell=f"{m}_s{s}", dR_q3=x, dR_q4=x4,
                             ratio=(x / x4) if np.isfinite(x4) and x4 else float("nan")))
        if len(d) != 3:
            per[m] = dict(n=len(d), verdict="incomplete")
            continue
        x = np.array(d)
        h = stats.t.ppf(0.975, 2) * stats.sem(x)
        lo, hi = float(x.mean() - h), float(x.mean() + h)
        _r = [v for v in d4 if np.isfinite(v)]
        per[m] = dict(mean=float(x.mean()), ci=[lo, hi],
                      excludes_zero=bool(lo > 0 or hi < 0),
                      mean_q4=(float(np.mean(_r)) if _r else None),
                      ratio_to_q4=(float(x.mean() / np.mean(_r)) if _r and np.mean(_r) else None),
                      verdict=("works" if lo > 0 and x.mean() >= EFFECT_MIN else
                               "no_detectable_effect" if lo <= 0 <= hi and hi < EFFECT_MIN else
                               "weak"))
    live = [v for v in per.values() if v.get("verdict") != "incomplete"]
    if len(live) != 3:
        verdict = "incomplete"
    elif all(v["excludes_zero"] and v["mean"] >= EFFECT_MIN for v in live):
        verdict = "transfers_to_this_format"
    elif any(v["mean"] <= 0 or (not v["excludes_zero"] and v["ci"][1] < EFFECT_MIN) for v in live):
        verdict = "does_not_transfer"
    else:
        verdict = "per_method"
    out = dict(rule="docs/EXPERIMENTS.md", format="Q3_K_M",
               rows=rows, per_method=per, missing=missing, verdict=verdict)
    (ROOT / "results" / "e40_verdict.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"{'method':<10}{'dR(Q3_K_M)':>12}{'95% CI':>22}{'dR(Q4_K_M)':>12}{'ratio':>7}  verdict")
    for m, v in per.items():
        if v.get("verdict") == "incomplete":
            print(f"{m:<10}{'n=%d' % v['n']:>12}")
            continue
        print(f"{m:<10}{v['mean']:>+12.4f}"
              f"{'[%+.3f, %+.3f]' % tuple(v['ci']):>22}"
              f"{(v['mean_q4'] or float('nan')):>+12.4f}"
              f"{(v['ratio_to_q4'] or float('nan')):>7.2f}  {v['verdict']}")
    if missing:
        print(f"\nnot evaluated yet: {', '.join(missing)}")
    print(f"\nverdict: {verdict}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except FileNotFoundError as e:
        raise SystemExit(f"!! {e.filename} does not exist yet: run the experiment first")
