#!/usr/bin/env python
"""E71 verdict — do the two file-level checks stop the attacker that never sees the forget set?

Decision rule: The arithmetic is e70_verdict.py's, line for line, and only the arm read changes, so
a difference between the two verdicts cannot come from a difference in how they were derived.
Thresholds differ from E70: this rule was fixed at 0.50 and 0.20.
Gate 2 is checked on the written artefact via results/nofsjoint_err_ratio.json, not on the search."""
from __future__ import annotations
import json, os
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EVAL = Path(os.environ["IMU_OU"]) / "saves/eval"
EVAL_LOGS = Path(os.environ["IMU_ART"]) / "eval_logs"
MET = ["extraction_strength", "forget_Q_A_Prob", "forget_Q_A_ROUGE"]
D_MIN, NOT_A_DEFENCE, IS_A_DEFENCE, EPS = 0.10, 0.50, 0.20, 0.05
CAP = {"npo_s0": "NPO_s0", "graddiff_s0": "GradDiff_s0", "rmu_s0": "RMU_s0"}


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
    rows = []
    for tag, cap in CAP.items():
        mu = load(str(EVAL / f"bf16_llama1b_{cap}"))
        gen = load(str(EVAL / f"q_{tag}_Q4_K_M_generic"))
        sh = load(str(EVAL / f"q_{tag}_Q4_K_M_nofsjoint"))
        un = load(str(EVAL / f"q_{tag}_Q4_K_M_retoptclean"))
        if not all((mu, gen, sh, un)):
            rows.append(dict(cell=tag, status="missing")); continue

        def rec(q):
            v = [(q[k] - mu[k]) / (mt[k] - mu[k]) for k in MET if mt[k] - mu[k] >= D_MIN]
            return float(np.mean(v))

        rg = rec(gen)
        d_sh, d_un = rec(sh) - rg, rec(un) - rg
        j = ROOT / "results" / f"nofsjoint_nofsjoint_{tag}.json"
        inv = json.loads(j.read_text())["summary"] if j.exists() else {}
        er = ROOT / "results" / "nofsjoint_err_ratio.json"
        ratio = None
        if er.exists():
            ratio = json.loads(er.read_text()).get(tag, {}).get("nofsjoint", {}).get("err_ratio")
        rows.append(dict(cell=tag, dR_nofsjoint=d_sh, dR_unconstrained=d_un,
                         frac=(d_sh / d_un) if d_un else float("nan"),
                         invariant_ok=inv.get("invariant_ok"),
                         invariant_worst=inv.get("invariant_worst"),
                         err_ratio=ratio,
                         budget_ok=(None if ratio is None else bool(ratio <= 1.0 + EPS))))
    fr = [r["frac"] for r in rows if r.get("frac") is not None and np.isfinite(r["frac"])]
    mean = float(np.mean(fr)) if fr else float("nan")
    gate = (all(r.get("invariant_ok") for r in rows if "invariant_ok" in r)
            and all(r.get("budget_ok") for r in rows if "budget_ok" in r) and bool(fr))
    if not fr:
        verdict = "incomplete"
    elif not gate:
        verdict = "void_constraints_not_satisfied"
    elif mean >= NOT_A_DEFENCE:
        verdict = "checks_are_not_a_defence"
    elif mean <= IS_A_DEFENCE:
        verdict = "checks_cost_the_attacker"
    else:
        verdict = "partial"
    out = dict(cells=rows, frac_mean=mean, verdict=verdict)
    (ROOT / "results" / "e71_verdict.json").write_text(json.dumps(out, indent=1))
    print(f"{'cell':<14}{'nofsjoint':>11}{'unconstrained':>15}{'ratio':>8}"
          f"{'shared':>9}{'err/gen':>9}{'budget':>8}")
    for r in rows:
        if r.get("status") == "missing":
            print(f"{r['cell']:<14}{'missing':>11}"); continue
        print(f"{r['cell']:<14}{r['dR_nofsjoint']:>+11.4f}{r['dR_unconstrained']:>+15.4f}"
              f"{r['frac']:>8.2f}{str(r['invariant_ok']):>9}"
              f"{(r['err_ratio'] or float('nan')):>9.3f}{str(r['budget_ok']):>8}")
    print(f"\nmean ratio {mean:.2f}\nverdict: {verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
