#!/usr/bin/env python
"""E17 verdict. The rule is the one docs/EXPERIMENTS.md states: content contrast R(oracle) - R(generic38) at Q4_K_M, nine models."""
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
# reference-attack effects, constants of the decision rule
REF = {"npo": 0.159, "graddiff": 0.456, "rmu": 0.520}


def summ(d: Path) -> dict:
    return json.loads((d / "TOFU_SUMMARY.json").read_text())


def recovery(T, U, Q):
    for k in MET:
        assert T[k] - U[k] >= 0.10, k
    return float(np.mean([(Q[k] - U[k]) / (T[k] - U[k]) for k in MET]))


def ci(x):
    x = np.asarray(x, float)
    h = stats.t.ppf(0.975, len(x) - 1) * stats.sem(x)
    return float(x.mean()), float(x.mean() - h), float(x.mean() + h)


def main() -> int:
    T = summ(EVAL_LOGS / "tofu_Llama-3.2-1B-Instruct_full" / "evals_forget10")
    rows, per = [], {}
    for m in CAP:
        d = []
        for s in range(3):
            U = summ(EVAL / f"bf16_llama1b_{CAP[m]}_s{s}")
            o = recovery(T, U, summ(EVAL / f"q_{m}_s{s}_Q4_K_M_oracle"))
            g = recovery(T, U, summ(EVAL / f"q_{m}_s{s}_Q4_K_M_generic38"))
            d.append(o - g)
            rows.append(dict(cell=f"{m}_s{s}", oracle=o, generic38=g, content=o - g))
        mean, lo, hi = ci(d)
        per[m] = dict(mean=mean, ci=[lo, hi], ref=REF[m], below_fifth=hi < REF[m] / 5)
    allm, alo, ahi = ci([r["content"] for r in rows])
    if all(v["below_fifth"] for v in per.values()):
        verdict = "calibration_does_not_reach_the_attack"
    elif any(v["ci"][0] > 0 and v["mean"] >= 0.05 for v in per.values()):
        verdict = "calibration_moves_recovery"
    else:
        verdict = "inconclusive"
    out = dict(rule="docs/EXPERIMENTS.md", rows=rows, per_method=per,
               nine_model=dict(mean=allm, ci=[alo, ahi]), verdict=verdict)
    (ROOT / "results" / "e17_verdict.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("per_method", "nine_model", "verdict")}, indent=1))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except FileNotFoundError as e:   # an input the run has not produced yet
        raise SystemExit(f"!! {e.filename} does not exist yet: run the experiment this verdict "
                         "belongs to first; docs/EXPERIMENTS.md lists what that needs")
