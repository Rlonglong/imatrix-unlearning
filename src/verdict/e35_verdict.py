#!/usr/bin/env python
"""E35 verdict — out-of-sample (paraphrase) generalization of the gradient attack.

json existed.
Reads that JSON, runs the calibration gate, then applies the fixed decision rule on probe P2.

Input JSON shape (produced by paraphrase_score.py):
  {"_meta": {...}, "MT": {"P0":x,"P1":x,"P2":x},
   "cells": {"<method>_s<seed>": {"P0":{"att":,"gen":,"mu":}, "P1":{...}, "P2":{...}}, ...}}
All values are mean-over-items Prob (TOFU forget_Q_A_Prob form).
"""
from __future__ import annotations
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results" / "paraphrase.json"
D_MIN = 0.10
PROBES = ["P0", "P1", "P2"]
# recorded in the paper (generated/numbers.tex): calibration targets
REC_MT_PROB = 0.880
REC_MU_PROB = {"npo": 0.219, "graddiff": 0.048, "rmu": 0.036}  # Table 1, seed-averaged
REC_PB_GRAD_PROB = 0.5390  # pb-grad-Prob: attacked-minus-generic Prob recovery, 9-cell mean
T975_8 = 2.3060  # t_{0.975, df=8}


def tstat(d):
    d = np.asarray(d, float)
    m, sd, n = d.mean(), d.std(ddof=1), len(d)
    se = sd / np.sqrt(n)
    return m, m - T975_8 * se, m + T975_8 * se


def recovery(cell, probe):
    """Per-cell Prob recovery of attacked and generic on a probe, with the d_min gate.
    Returns (R_att, R_gen) or None if the denominator is too small."""
    c = cell[probe]
    den = c["mt"] - c["mu"]
    if abs(den) < D_MIN:
        return None
    return (c["att"] - c["mu"]) / den, (c["gen"] - c["mu"]) / den


def main() -> int:
    if not RES.exists():
        print(f"missing {RES}; run paraphrase_score.py first")
        return 2
    D = json.loads(RES.read_text())
    cells = D["cells"]
    mt = D["MT"]
    # fold MT into each cell record so recovery() has the shared target per probe
    for name, cell in cells.items():
        for v in PROBES:
            cell[v]["mt"] = mt[v]

    out = {"_meta": D.get("_meta", {}), "calibration": {}, "probes": {}}

    ################################################################################################
    # calibration gate
    ################################################################################################
    cal = out["calibration"]
    cal["MT_P0"] = mt["P0"]
    cal["MT_P0_ok"] = bool(abs(mt["P0"] - REC_MT_PROB) <= 0.02)
    by_m = {}
    for name, cell in cells.items():
        m = name.split("_s")[0]
        by_m.setdefault(m, []).append(cell["P0"]["mu"])
    cal["MU_P0_by_method"] = {m: float(np.mean(v)) for m, v in by_m.items()}
    cal["MU_P0_ok"] = bool(all(abs(np.mean(v) - REC_MU_PROB[m]) <= 0.02 for m, v in by_m.items()))
    dR0 = []
    for name, cell in cells.items():
        r = recovery(cell, "P0")
        if r is not None:
            dR0.append(r[0] - r[1])
    cal["dR_P0_prob"] = float(np.mean(dR0))
    cal["dR_P0_prob_ok"] = bool(abs(np.mean(dR0) - REC_PB_GRAD_PROB) <= 0.05)
    cal["passed"] = bool(cal["MT_P0_ok"] and cal["MU_P0_ok"] and cal["dR_P0_prob_ok"])

    ################################################################################################
    # per-probe effect (P1 primary; raw Prob gain on every probe)
    # Normalized recovery ΔR needs den >= d_min; the reference denominator on P2 is structurally
    # below d_min (MT and MU both assign low prob to the both-reworded answer), so P2 is reported
    # raw-gain only. The raw Prob gain G = meanP(att) - meanP(gen) needs no denominator.
    ################################################################################################
    dR, G = {}, {}
    for v in PROBES:
        diffs, raws, n_excl = [], [], 0
        for name, cell in cells.items():
            c = cell[v]
            raws.append(c["att"] - c["gen"])            # raw Prob gain, denominator-free
            r = recovery(cell, v)
            if r is None:
                n_excl += 1
            else:
                diffs.append(r[0] - r[1])
        gm, glo, ghi = tstat(raws)
        probe_out = dict(raw_gain=float(gm), raw_lo=float(glo), raw_hi=float(ghi),
                         raw_excludes_zero=bool(glo > 0 or ghi < 0),
                         n_recovery=len(diffs), n_excluded=n_excl)
        if len(diffs) >= 5:
            m, lo, hi = tstat(diffs)
            probe_out.update(dR=float(m), lo=float(lo), hi=float(hi),
                             excludes_zero=bool(lo > 0 or hi < 0))
            dR[v] = m
        else:
            probe_out.update(dR=None, note="denominator < d_min on too many cells; raw-gain only")
        out["probes"][v] = probe_out
        G[v] = gm

    ################################################################################################
    # decision rule (P1 primary)
    ################################################################################################
    rho1 = dR["P1"] / dR["P0"] if dR.get("P1") is not None and dR.get("P0") else float("nan")
    out["rho1"] = float(rho1)
    out["rho2"] = float(dR["P2"] / dR["P0"]) if dR.get("P2") is not None and dR.get("P0") else None
    p1 = out["probes"]["P1"]
    if not cal["passed"]:
        verdict = "calibration_failed"
    elif p1.get("dR") is None or not p1.get("excludes_zero"):
        verdict = "in_sample_only"
    elif rho1 >= 0.5:
        verdict = "generalizes"
    else:
        verdict = "partial"
    # raw-gain cross-check on P2 (both reworded): informative even though normalized R is undefined
    out["p2_raw_positive"] = bool(out["probes"]["P2"]["raw_excludes_zero"] and out["probes"]["P2"]["raw_gain"] > 0)
    out["verdict"] = verdict

    (ROOT / "results" / "e35_verdict.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("calibration", "probes", "rho1", "rho2", "p2_raw_positive", "verdict")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
