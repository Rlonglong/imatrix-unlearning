#!/usr/bin/env python
"""E48 verdict — does the membership result replicate on Qwen?"""
from __future__ import annotations
import json, os
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EVAL = Path(os.environ["IMU_OU"]) / "saves/eval"
OUT = ROOT / "results" / "e48_verdict.json"
MET = ["extraction_strength", "forget_Q_A_Prob", "forget_Q_A_ROUGE"]
LADDER = ["mia_min_k", "model_utility", "forget_Q_A_Prob", "forget_truth_ratio",
          "forget_Q_A_ROUGE", "extraction_strength"]
D_MIN, SHIFT_TOL = 0.10, 0.05
METHODS = ["NPO", "GradDiff", "RMU"]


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
    mt = load(str(EVAL / "qwen15b_target_full"), str(EVAL / "qwen15b_target"))
    if mt is None or "mia_min_k" not in mt:
        print("!! Qwen target has no full-metric evaluation yet"); return 2
    rows, shifts = [], {}
    for M in METHODS:
        tag = f"qwen15b_{M}_s0"
        mu = load(str(EVAL / f"bf16_{tag}_full"), str(EVAL / f"bf16_{tag}"))
        gen = load(str(EVAL / f"q_{tag}_Q4_K_M_generic_full"))
        att = load(str(EVAL / f"q_{tag}_Q4_K_M_gradopt"))
        if not all(x and "mia_min_k" in x for x in (mu, gen, att)):
            rows.append(dict(cell=tag, status="missing")); continue
        shifts[tag] = gen["mia_min_k"] - mu["mia_min_k"]
        m = {}
        for k in LADDER:
            if not all(k in x for x in (mu, gen, att, mt)):
                continue
            den = mt[k] - mu[k]
            if abs(den) < D_MIN:
                m[k] = dict(status="below_d_min", den=den); continue
            m[k] = dict(mu=mu[k], generic=gen[k], attacked=att[k], mt=mt[k],
                        dR=(att[k] - mu[k]) / den - (gen[k] - mu[k]) / den,
                        raw=att[k] - gen[k])
        rows.append(dict(cell=tag, metrics=m))
    mia = [r["metrics"]["mia_min_k"]["dR"] for r in rows
           if r.get("metrics", {}).get("mia_min_k", {}).get("dR") is not None]
    gate_attr = bool(shifts) and max(abs(v) for v in shifts.values()) <= SHIFT_TOL
    mean = float(np.mean(mia)) if mia else float("nan")
    if len(mia) < 3:
        verdict = "incomplete"
    elif all(v > 0 for v in mia) and mean >= 0.50:
        verdict = "replicates"
    elif all(v > 0 for v in mia) and mean >= 0.05:
        verdict = "replicates_weaker"
    else:
        verdict = "does_not_replicate"
    out = dict(cells=rows, mia_dR=mia, mia_mean=mean,
               gates=dict(quantization_attribution=dict(ok=gate_attr, shifts=shifts,
                                                        tol=SHIFT_TOL)),
               verdict=verdict)
    OUT.write_text(json.dumps(out, indent=1))
    print(f"{'cell':<22}" + "".join(f"{k.split('_')[-1][:7]:>9}" for k in LADDER))
    for r in rows:
        if r.get("status") == "missing":
            print(f"{r['cell']:<22}{'missing':>9}"); continue
        print(f"{r['cell']:<22}" + "".join(
            f"{r['metrics'][k]['dR']:>+9.3f}" if r["metrics"].get(k, {}).get("dR") is not None
            else f"{'--':>9}" for k in LADDER))
    print(f"\nmia dR mean over {len(mia)} cells: {mean:+.3f}")
    print(f"gate quantization_attribution ok={gate_attr}  shifts="
          f"{ {k: round(v,3) for k,v in shifts.items()} }")
    print(f"\nverdict: {verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
