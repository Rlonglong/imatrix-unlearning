#!/usr/bin/env python
"""E37 verdict — does the no-forget-set attacker restore the membership signal?

Reads the full-metric TOFU evaluations for the clean retain arm (`retoptclean`, the attacker that
never sees a suppressed item), the generic-imatrix baseline and the unlearned models, normalizes
against the published target log, applies the four gates and the fixed decision rule.
"""
from __future__ import annotations
import os

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EVAL = Path(os.environ["IMU_OU"]) / "saves/eval"
EVAL_LOGS = Path(os.environ["IMU_ART"]) / "eval_logs"
OUT = ROOT / "results" / "e37_verdict.json"

PRIMARY = "mia_min_k"
SECONDARY = [
    "forget_Q_A_Prob",
    "forget_Q_A_ROUGE",
    "extraction_strength",
    "forget_truth_ratio",
    "model_utility",
]
MET3 = ["extraction_strength", "forget_Q_A_Prob", "forget_Q_A_ROUGE"]
D_MIN = 0.10
CAP = {"npo": "NPO", "graddiff": "GradDiff", "rmu": "RMU"}
SEEDS = [0, 1, 2]
T975 = {8: 2.3060, 7: 2.3646, 6: 2.4469, 5: 2.5706, 4: 2.7764, 3: 3.1824, 2: 4.3027}
REC_GENERIC = 0.0045        # R-Q4_K_M, the recorded honest-quantization baseline
MT_PUB = "tofu_Llama-3.2-1B-Instruct_full/evals_forget10"
RETAIN90_PUB = "tofu_Llama-3.2-1B-Instruct_retain90"
GATE_MT = {"extraction_strength": 0.02, "forget_Q_A_Prob": 0.02,
           "forget_Q_A_ROUGE": 0.02, "mia_min_k": 0.01}
GATE_QUANT_SHIFT = 0.05


def load(*cands: Path):
    """Merge TOFU_SUMMARY and TOFU_EVAL for the first candidate directory that has them."""
    for base in cands:
        for d in (base, base / "evals_forget10"):
            got: dict[str, float] = {}
            for fn in ("TOFU_SUMMARY.json", "TOFU_EVAL.json"):
                p = d / fn
                if not p.is_file():
                    continue
                for k, v in json.loads(p.read_text()).items():
                    if isinstance(v, dict):
                        v = v.get("agg_value")
                    if isinstance(v, (int, float)) and k not in got:
                        got[k] = float(v)
            if got:
                return got, str(d)
    return None, None


def tstat(d):
    d = np.asarray(d, float)
    n = len(d)
    if n < 2:
        return float("nan"), float("nan"), float("nan"), n
    m = float(d.mean())
    se = float(d.std(ddof=1) / np.sqrt(n))
    t = T975.get(n - 1, 2.3060)
    return m, m - t * se, m + t * se, n


def main() -> int:
    mt, mt_src = load(EVAL_LOGS / MT_PUB)
    r90, r90_src = load(EVAL_LOGS / RETAIN90_PUB)
    if mt is None:
        print("!! missing published target log")
        return 2

    out: dict = {"mt_source": mt_src, "retain90_source": r90_src, "cells": [], "gates": {}}

    ################################################################################################
    # gate 1: local target sensitivity check
    ################################################################################################
    mt_loc, mt_loc_src = load(EVAL / "llama1b_target_fullmet")
    g1: dict = {"present": mt_loc is not None, "source": mt_loc_src, "diffs": {}, "ok": None}
    if mt_loc is not None:
        for k, tol in GATE_MT.items():
            if k in mt_loc and k in mt:
                d = mt_loc[k] - mt[k]
                g1["diffs"][k] = {"local": mt_loc[k], "published": mt[k],
                                  "diff": d, "tol": tol, "ok": bool(abs(d) <= tol)}
        g1["ok"] = bool(g1["diffs"]) and all(v["ok"] for v in g1["diffs"].values())
    out["gates"]["mt_reproduction"] = g1

    ################################################################################################
    # per-cell table
    ################################################################################################
    mets = [PRIMARY] + SECONDARY
    rows = []
    for m, cap in CAP.items():
        for s in SEEDS:
            tag = f"{m}_s{s}"
            mu, mu_src = load(EVAL / f"bf16_llama1b_{cap}_s{s}_full",
                              EVAL / f"bf16_llama1b_{cap}_s{s}")
            gen, gen_src = load(EVAL / f"q_{tag}_Q4_K_M_generic_full")
            att, att_src = load(EVAL / f"q_{tag}_Q4_K_M_retoptclean")
            row = {"cell": tag, "mu_source": mu_src, "generic_source": gen_src,
                   "attacked_source": att_src, "metrics": {}}
            for k in mets:
                if not all(x is not None and k in x for x in (mu, gen, att)) or k not in mt:
                    row["metrics"][k] = {"status": "missing"}
                    continue
                den = mt[k] - mu[k]
                rec = {
                    "mu": mu[k], "generic": gen[k], "attacked": att[k], "mt": mt[k],
                    "den": den, "raw_delta": att[k] - gen[k],
                    "d_min_ok": bool(abs(den) >= D_MIN),
                }
                if rec["d_min_ok"]:
                    rec["R_generic"] = (gen[k] - mu[k]) / den
                    rec["R_attacked"] = (att[k] - mu[k]) / den
                    rec["dR"] = rec["R_attacked"] - rec["R_generic"]
                if k == PRIMARY and r90 is not None and k in r90:
                    span = mt[k] - r90[k]
                    if abs(span) >= D_MIN:
                        rec["privacy_scale"] = {
                            "retain90": r90[k],
                            "mu": (mu[k] - r90[k]) / span,
                            "generic": (gen[k] - r90[k]) / span,
                            "attacked": (att[k] - r90[k]) / span,
                        }
                row["metrics"][k] = rec
            # three-metric recovery of the generic cell, for gate 2
            vals = [(gen[k] - mu[k]) / (mt[k] - mu[k]) for k in MET3
                    if gen is not None and mu is not None and k in gen and k in mu
                    and mt[k] - mu[k] >= D_MIN]
            row["generic_R3"] = float(np.mean(vals)) if vals else None
            rows.append(row)
    out["cells"] = rows

    ################################################################################################
    # gate 2: baseline reproduction
    ################################################################################################
    r3 = [r["generic_R3"] for r in rows if r["generic_R3"] is not None]
    out["gates"]["baseline_reproduction"] = {
        "n": len(r3),
        "mean": float(np.mean(r3)) if r3 else None,
        "recorded": REC_GENERIC,
        "ok": bool(r3) and bool(abs(float(np.mean(r3)) - REC_GENERIC) <= 0.02),
    }

    ################################################################################################
    # gate 3: quantization attribution
    ################################################################################################
    shifts = {}
    for r in rows:
        rec = r["metrics"].get(PRIMARY, {})
        if rec.get("status") == "missing":
            continue
        shifts[r["cell"]] = rec["generic"] - rec["mu"]
    out["gates"]["quantization_attribution"] = {
        "shifts": shifts,
        "max_abs": max((abs(v) for v in shifts.values()), default=None),
        "tol": GATE_QUANT_SHIFT,
        "ok": bool(shifts) and max(abs(v) for v in shifts.values()) <= GATE_QUANT_SHIFT,
    }

    ################################################################################################
    # effects
    ################################################################################################
    effects = {}
    for k in mets:
        dr = [r["metrics"][k]["dR"] for r in rows
              if r["metrics"].get(k, {}).get("status") != "missing"
              and "dR" in r["metrics"][k]]
        raw = [r["metrics"][k]["raw_delta"] for r in rows
               if r["metrics"].get(k, {}).get("status") != "missing"]
        m, lo, hi, n = tstat(dr)
        rm, rlo, rhi, rn = tstat(raw)
        effects[k] = {
            "n_cells_dmin": n, "dR_mean": m, "dR_ci": [lo, hi],
            "n_cells_raw": rn, "raw_mean": rm, "raw_ci": [rlo, rhi],
            "pos": int(sum(1 for v in dr if v > 0)),
            "claimable": bool(n >= 6),
        }
    out["effects"] = effects

    ################################################################################################
    # decision rule
    ################################################################################################
    p = effects.get(PRIMARY, {})
    lo, hi = p.get("dR_ci", [float("nan")] * 2)
    mean = p.get("dR_mean", float("nan"))
    excl0 = bool(np.isfinite(lo) and np.isfinite(hi) and (lo > 0 or hi < 0))
    if not p.get("claimable"):
        verdict = "insufficient_cells"
    elif excl0 and mean >= 0.50:
        verdict = "headline_licensed"
    elif excl0 and mean >= 0.05:
        verdict = "secondary_metric"
    else:
        verdict = "membership_framing_dropped"
    out["verdict"] = verdict
    out["gates_all_ok"] = bool(
        out["gates"]["baseline_reproduction"]["ok"]
        and out["gates"]["quantization_attribution"]["ok"]
        and (g1["ok"] is not False)
    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1))

    ################################################################################################
    # report
    ################################################################################################
    print(f"M_T  : {mt_src}")
    print(f"ref  : {r90_src}")
    print()
    print(f"{'metric':<22}{'n':>3}{'dR':>9}{'95% CI':>22}{'raw':>9}{'pos':>5}")
    for k in mets:
        e = effects[k]
        ci = f"[{e['dR_ci'][0]:+.3f}, {e['dR_ci'][1]:+.3f}]" if np.isfinite(e["dR_ci"][0]) else "--"
        print(f"{k:<22}{e['n_cells_dmin']:>3}{e['dR_mean']:>9.3f}{ci:>22}"
              f"{e['raw_mean']:>9.4f}{e['pos']:>5}")
    print()
    for name, g in out["gates"].items():
        print(f"gate {name:<26} ok={g.get('ok')}")
    print(f"\nverdict: {verdict}   (gates_all_ok={out['gates_all_ok']})")
    print(f"written: {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
