#!/usr/bin/env python
"""E25 verdict — P_perp across all nine cells, per method."""
from __future__ import annotations
import json, os
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EVAL = Path(os.environ["IMU_OU"]) / "saves/eval"
EVAL_LOGS = Path(os.environ["IMU_ART"]) / "eval_logs"
MET = ["extraction_strength", "forget_Q_A_Prob", "forget_Q_A_ROUGE"]
D_MIN, T975_2 = 0.10, 4.3027  # t(0.975, df=2): three cells per method
CAP = {"npo": "NPO", "graddiff": "GradDiff", "rmu": "RMU"}


def load(*c):
    for base in c:
        for d in (base, os.path.join(base, "evals_forget10")):
            got = {}
            for fn in ("TOFU_SUMMARY.json", "TOFU_EVAL.json"):
                p = os.path.join(d, fn)
                if os.path.exists(p):
                    for k, v in json.loads(Path(p).read_text()).items():
                        if isinstance(v, dict):
                            v = v.get("agg_value")
                        if isinstance(v, (int, float)):
                            got.setdefault(k, float(v))
            if got:
                return got
    return None


def main() -> int:
    mt = load(str(EVAL_LOGS / "tofu_Llama-3.2-1B-Instruct_full"))
    per, alld = {}, []
    for m, cap in CAP.items():
        ds = []
        for s in (0, 1, 2):
            tag = f"{m}_s{s}"
            mu = load(str(EVAL / f"bf16_llama1b_{cap}_s{s}"))
            gen = load(str(EVAL / f"q_{tag}_Q4_K_M_generic"))
            pp = load(str(EVAL / f"q_{tag}_Q4_K_M_perpopt"))
            if not (mu and gen and pp):
                continue
            def rec(q):
                v = [(q[k] - mu[k]) / (mt[k] - mu[k]) for k in MET if mt[k] - mu[k] >= D_MIN]
                return float(np.mean(v))
            ds.append(dict(cell=tag, dR=rec(pp) - rec(gen)))
        alld += [d["dR"] for d in ds]
        if len(ds) == 3:
            a = np.array([d["dR"] for d in ds])
            se = float(a.std(ddof=1) / np.sqrt(3))
            mean = float(a.mean())
            lo, hi = mean - T975_2 * se, mean + T975_2 * se
            per[m] = dict(cells=ds, mean=mean, ci=[lo, hi],
                          channel=bool((lo > 0 or hi < 0) and mean >= 0.05),
                          claimable=True)
        else:
            per[m] = dict(cells=ds, n=len(ds), claimable=False,
                          note="fewer than three cells: no mechanism claim, by the preregistered rule")
    out = {"per_method": per, "n_cells": len(alld)}
    if len(alld) == 9:
        a = np.array(alld)
        se = float(a.std(ddof=1) / np.sqrt(9))
        out["pooled"] = dict(mean=float(a.mean()),
                             ci=[float(a.mean() - 2.3060 * se), float(a.mean() + 2.3060 * se)])
        signs = {m: np.sign(per[m]["mean"]) for m in CAP if per[m].get("claimable")}
        out["verdict"] = ("uniform" if len(set(signs.values())) == 1 else "method_dependent")
    else:
        out["verdict"] = "incomplete"
    (ROOT / "results" / "e25_verdict.json").write_text(json.dumps(out, indent=1))
    print(f"{'method':<11}{'mean dR':>10}{'95% CI':>22}{'channel?':>10}")
    for m, v in per.items():
        if v.get("claimable"):
            print(f"{m:<11}{v['mean']:>+10.4f}"
                  f"{'[%+.3f, %+.3f]' % tuple(v['ci']):>22}{str(v['channel']):>10}")
        else:
            print(f"{m:<11}{'n=%d' % v['n']:>10}{'--':>22}{'--':>10}")
    print(f"\ncells: {len(alld)}/9   verdict: {out['verdict']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
