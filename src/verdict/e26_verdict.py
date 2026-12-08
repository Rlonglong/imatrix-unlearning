#!/usr/bin/env python
"""E26 verdict. The rule is the one docs/EXPERIMENTS.md states: dR = R(in-domain text, LM loss) - R(generic) on the three NPO cells, t-interval 2 df."""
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


def summ(d: Path) -> dict:
    return json.loads((d / "TOFU_SUMMARY.json").read_text())


def recovery(T, U, Q):
    for k in MET:
        assert T[k] - U[k] >= 0.10, k
    return float(np.mean([(Q[k] - U[k]) / (T[k] - U[k]) for k in MET]))


def main() -> int:
    T = summ(EVAL_LOGS / "tofu_Llama-3.2-1B-Instruct_full" / "evals_forget10")
    rows = []
    for s in range(3):
        U = summ(EVAL / f"bf16_llama1b_NPO_s{s}")
        G = summ(EVAL / f"q_npo_s{s}_Q4_K_M_generic")
        Q = summ(EVAL / f"q_npo_s{s}_Q4_K_M_lmindomain")
        rows.append(dict(cell=f"npo_s{s}", dR=recovery(T, U, Q) - recovery(T, U, G),
                         util_d=Q.get("model_utility", float("nan")) - G.get("model_utility", float("nan"))))
    d = np.array([r["dR"] for r in rows])
    h = stats.t.ppf(0.975, 2) * stats.sem(d)
    lo, hi, m = float(d.mean() - h), float(d.mean() + h), float(d.mean())
    if m >= 0.10 and lo > 0:
        verdict = "text_matters"
    elif lo <= 0 <= hi and hi < 0.10:
        verdict = "loss_form_matters"
    else:
        verdict = "partial"
    out = dict(rule="docs/EXPERIMENTS.md", rows=rows, mean=m, ci=[lo, hi], verdict=verdict)
    (ROOT / "results" / "e26_verdict.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except FileNotFoundError as e:   # an input the run has not produced yet
        raise SystemExit(f"!! {e.filename} does not exist yet: run the experiment this verdict "
                         "belongs to first; docs/EXPERIMENTS.md lists what that needs")
