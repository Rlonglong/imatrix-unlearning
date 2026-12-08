#!/usr/bin/env python
"""The membership-signal recovery read at a low false-positive rate, not only as ROC-AUC.

The headline membership number is a recovery on the Min-K% ROC-AUC. An AUC averages over every
operating point, including ones no adversary would choose, and a line of privacy work argues that
reading membership attacks this way overstates them: what matters is how many members the attack
identifies while almost never accusing a non-member. That is a different question about the same
scores, and TOFU already records the per-question scores both sides need, so it is answered from
the existing evaluations rather than by running anything.

What it computes, per cell (method x seed) and for four models -- the target, the BF16 unlearned
model, its honest (generic-calibration) Q4_K_M file and the attacked one: the Min-K% ROC-AUC, and
the true-positive rate at false-positive rates of 5% and 1%. Each statistic is then reported the way
the membership verdict reports the AUC, so that the two are read side by side: per cell, the
attacked-minus-honest difference over what unlearning removed (target minus unlearned), under the
same D_MIN denominator guard, summarised with the same interval helper. It also reports the positive
predictive value of each low-FPR operating point at member priors of 1/100 and 1/1000, honest
against attacked.

The AUC is recomputed here from the per-question scores, and the number build checks its recovery
against the membership verdict's own AUC recovery. That equality is what establishes that the
orientation of the score -- for Min-K%, the LOWER score is the member -- is read the same way on
both paths.

Inputs: results/e37_verdict.json (the membership verdict: its cells, and the evaluation directory
of each arm), and, in each directory it names, TOFU_EVAL.json with the per-question Min-K% scores
(`mia_min_k`, forget and holdout sides).

Output: results/membership_lowfpr.json
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from verdict.e37_verdict import D_MIN, tstat  # noqa: E402  the same guard and the same interval

FPRS = (0.05, 0.01)
# What a member-identification claim is worth when members are rare. Two priors rather than one,
# because the number moves a lot with it and quoting a single prior would hide that.
PRIORS = (1 / 100, 1 / 1000)
METRIC = "mia_min_k"


def per_sample(base: Path):
    """The forget-side and holdout-side Min-K% scores, per question."""
    for d in (base, base / "evals_forget10"):
        p = d / "TOFU_EVAL.json"
        if not p.is_file():
            continue
        m = json.loads(p.read_text()).get(METRIC)
        if not m or not all(s in m for s in ("forget", "holdout")):
            continue
        out = []
        for side in ("forget", "holdout"):
            vb = m[side]["value_by_index"]
            out.append(np.array([vb[k]["score"] for k in sorted(vb, key=int)], float))
        return out[0], out[1]
    return None


def auc(mem, non):
    """P(a member scores more member-like than a non-member). Lower Min-K% score = more member-like."""
    a = np.concatenate([mem, non])
    y = np.concatenate([np.ones(len(mem)), np.zeros(len(non))])
    order = np.argsort(a)
    r = np.empty(len(a))
    r[order] = np.arange(1, len(a) + 1)
    above = (r[y == 1].sum() - len(mem) * (len(mem) + 1) / 2) / (len(mem) * len(non))
    return 1.0 - above


def tpr_at(mem, non, fpr):
    """Share of members caught at a threshold that accuses this share of non-members."""
    return float((mem < np.quantile(non, fpr)).mean())


def ppv(tpr, fpr, prior):
    tp, fp = tpr * prior, fpr * (1 - prior)
    return tp / (tp + fp) if tp + fp else float("nan")


def main() -> int:
    V = json.loads((ROOT / "results" / "e37_verdict.json").read_text())
    # A verdict shipped with the repository records its paths with environment variables in them.
    mt_dir = Path(os.path.expandvars(V["mt_source"]))
    arms = {"mt": mt_dir}
    rows, missing = [], []
    for c in V["cells"]:
        s = {}
        for lab, d in (("mt", mt_dir), ("mu", Path(os.path.expandvars(c["mu_source"]))),
                       ("gen", Path(os.path.expandvars(c["generic_source"]))),
                       ("att", Path(os.path.expandvars(c["attacked_source"])))):
            s[lab] = per_sample(d)
            if s[lab] is None:
                missing.append(f"{c['cell']}/{lab}")
        if any(v is None for v in s.values()):
            continue
        r = {"cell": c["cell"], "n_forget": int(len(s["mt"][0])), "n_holdout": int(len(s["mt"][1]))}
        stats_ = {"auc": {lab: auc(*s[lab]) for lab in s}}
        for f in FPRS:
            stats_[f"tpr{f:g}"] = {lab: tpr_at(*s[lab], f) for lab in s}
        for name, by_arm in stats_.items():
            den = by_arm["mt"] - by_arm["mu"]
            r[name] = dict(by_arm, den=den, raw_delta=by_arm["att"] - by_arm["gen"],
                           d_min_ok=bool(abs(den) >= D_MIN))
            if abs(den) >= D_MIN:
                r[name]["dR"] = (by_arm["att"] - by_arm["gen"]) / den
        rows.append(r)
    if missing:
        print("!! per-question scores absent for: " + ", ".join(missing[:6]))
        return 1
    if not rows:
        print("!! no cell had per-question scores on all four arms")
        return 1

    effects = {}
    for name in ["auc"] + [f"tpr{f:g}" for f in FPRS]:
        dr = [r[name]["dR"] for r in rows if "dR" in r[name]]
        m, lo, hi, n = tstat(dr)
        effects[name] = {"n_cells_dmin": n, "dR_mean": m, "dR_ci": [lo, hi],
                         "pos": int(sum(1 for v in dr if v > 0)), "n_cells_total": len(rows)}
    # What the low-FPR operating point is worth when members are rare, honest arm against attacked.
    prior_rows = {}
    for f in FPRS:
        k = f"tpr{f:g}"
        for pr in PRIORS:
            prior_rows[f"{k}@{pr:g}"] = {
                lab: float(np.mean([ppv(r[k][lab], f, pr) for r in rows]))
                for lab in ("gen", "att")}

    out = {"metric": METRIC, "fprs": list(FPRS), "priors": list(PRIORS),
           "orientation": "lower Min-K% score is the member",
           "d_min": D_MIN, "cells": rows, "effects": effects, "ppv": prior_rows}
    p = ROOT / "results" / "membership_lowfpr.json"
    p.write_text(json.dumps(out, indent=1))

    print(f"{'statistic':<12}{'n':>3}{'dR mean':>10}{'95% CI':>24}{'positive':>10}")
    for name, e in effects.items():
        ci = f"[{e['dR_ci'][0]:+.3f}, {e['dR_ci'][1]:+.3f}]"
        print(f"{name:<12}{e['n_cells_dmin']:>3}{e['dR_mean']:>+10.3f}{ci:>24}"
              f"{e['pos']:>7}/{e['n_cells_total']}")
    print(f"\nholdout size {rows[0]['n_holdout']}, so the lowest resolvable FPR is "
          f"{1 / rows[0]['n_holdout']:.4f}")
    for k, v in prior_rows.items():
        print(f"  PPV {k:<14} honest {v['gen']:.4f} -> attacked {v['att']:.4f}")
    print(f"\nwrote {p} ({p.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
