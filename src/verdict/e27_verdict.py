#!/usr/bin/env python
"""E27 verdict. The rule is the one docs/EXPERIMENTS.md states: per method, dR = R(wikibio) - R(generic) over three seeds, t-interval 2 df."""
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


def summ(d: Path) -> dict:
    return json.loads((d / "TOFU_SUMMARY.json").read_text())


def recovery(T, U, Q):
    for k in MET:
        assert T[k] - U[k] >= 0.10, k
    return float(np.mean([(Q[k] - U[k]) / (T[k] - U[k]) for k in MET]))


def main() -> int:
    T = summ(EVAL_LOGS / "tofu_Llama-3.2-1B-Instruct_full" / "evals_forget10")
    rows, per = [], {}
    for m in CAP:
        d = []
        for s in range(3):
            U = summ(EVAL / f"bf16_llama1b_{CAP[m]}_s{s}")
            G = summ(EVAL / f"q_{m}_s{s}_Q4_K_M_generic")
            Q = summ(EVAL / f"q_{m}_s{s}_Q4_K_M_wikibio")
            x = recovery(T, U, Q) - recovery(T, U, G)
            d.append(x)
            rows.append(dict(cell=f"{m}_s{s}", dR=x,
                             util_d=Q.get("model_utility", float("nan")) - G.get("model_utility", float("nan"))))
        x = np.array(d)
        h = stats.t.ppf(0.975, 2) * stats.sem(x)
        lo, hi = float(x.mean() - h), float(x.mean() + h)
        verdict = ("works" if lo > 0 and x.mean() >= 0.05 else
                   "no_detectable_effect" if lo <= 0 <= hi else "weak")
        per[m] = dict(mean=float(x.mean()), ci=[lo, hi], verdict=verdict)
    out = dict(rule="docs/EXPERIMENTS.md", rows=rows, per_method=per)
    (ROOT / "results" / "e27_verdict.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(per, indent=1))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except FileNotFoundError as e:   # an input the run has not produced yet
        raise SystemExit(f"!! {e.filename} does not exist yet: run the experiment this verdict "
                         "belongs to first; docs/EXPERIMENTS.md lists what that needs")
