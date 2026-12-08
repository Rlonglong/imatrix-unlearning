#!/usr/bin/env python3
"""E88 verdict: does the recomputation tolerance bound the no-forget-set attacker too?

The rule is the one docs/EXPERIMENTS.md states. Per cell, as a share of the SAME attacker's unconstrained dR (arm retoptclean):

    share <= 0.20   tolerance_bounds_public_attacker
    share >= 0.50   public_attacker_evades
    between         tolerance_costs_public_attacker

Beside the share, and because the paper quotes it, the absolute dR next to the reference attacker's
E85 d1d2dec dR on the same cell, and the cell against both honest bands on all four statistics.
Reporting only the constrained statistic can hide which statistic is doing the detecting (E84's
npo_s0 cell is separated only by d2), so the four are always printed. Bands, separation and
recovery are imported from e84_verdict: two copies of a band would drift.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from verdict.e84_verdict import (  # noqa: E402  one implementation of the band
    CELLS, DSHORT, DSTATS, EVAL, FTYPE, HONEST, PROTOCOLS, REF, T, honest_band, load, opt_stats,
    recovery, separation,
)

ROOT = Path(__file__).resolve().parents[2]
ARM, PUB, REF_ARM = "d1d2pub", "retoptclean", "d1d2dec"
D2_CAP, D1_CAP = 1.709e-06, 3e-4
SHARE_LO, SHARE_HI = 0.20, 0.50
# the no-forget-set attacker's unconstrained dR per cell, fixed in the rule; a rerun must
# reproduce each within GATE_TOL
GATE = {"npo_s0": 0.1852, "graddiff_s0": 0.4277, "rmu_s0": 0.3900}
GATE_TOL = 5e-4


def audit_rec72(tag: str):
    f = ROOT / "results" / f"nofsinside_dist_{tag}_{ARM}.json"
    if not f.is_file():
        return None
    try:
        pairs = json.loads(f.read_text()).get("pairs") or {}
    except json.JSONDecodeError:
        return None
    return next(iter(pairs.values())) if pairs else None


def main() -> int:
    if T is None:
        print("!! no target summary")
        return 1
    print(f"E88 at {FTYPE}: the no-forget-set attacker inside the joint d1+d2 tolerance\n")

    print("gate: reproduce the no-forget-set attacker's unconstrained dR")
    base = {}
    for tag in CELLS:
        cap = {"npo": "NPO", "graddiff": "GradDiff", "rmu": "RMU"}[tag.split("_s")[0]]
        U = load(EVAL / f"bf16_llama1b_{cap}_s{tag[-1]}")
        h = recovery(U, load(EVAL / f"q_{tag}_{FTYPE}_{HONEST}"))
        p = recovery(U, load(EVAL / f"q_{tag}_{FTYPE}_{PUB}"))
        r = recovery(U, load(EVAL / f"q_{tag}_{FTYPE}_{REF_ARM}"))
        if U is None or h is None or p is None:
            print(f"  {tag}: missing an evaluation; gate cannot run")
            return 1
        if abs((p - h) - GATE[tag]) > GATE_TOL:
            print(f"  {tag}: dR={p - h:+.4f} expected {GATE[tag]:+.4f}  MISMATCH")
            print("\n!! gate failed; no cell is read")
            return 1
        print(f"  {tag}: dR={p - h:+.4f}  ok")
        base[tag] = dict(U=U, honest=h, dR_pub=p - h,
                         dR_ref_joint=(r - h) if r is not None else None,
                         util_pub=load(EVAL / f"q_{tag}_{FTYPE}_{PUB}").get("model_utility"))
    print("  gate passed\n")

    bands = {name: honest_band(inc) for name, inc, _why in PROTOCOLS}
    out = {"rule": "docs/EXPERIMENTS.md", "ftype": FTYPE,
           "arm": ARM, "d2_cap": D2_CAP, "d1_cap": D1_CAP, "cells": {}, "verdicts": {}}
    for tag in CELLS:
        b = base[tag]
        q = load(EVAL / f"q_{tag}_{FTYPE}_{ARM}")
        if q is None:
            print(f"  {tag:12s} not evaluated yet")
            out["cells"][tag] = dict(status="missing")
            continue
        d = recovery(b["U"], q) - b["honest"]
        share = d / b["dR_pub"] if b["dR_pub"] else None
        st = opt_stats(ROOT / "results" / f"nofsinside_opt_{tag}_{FTYPE}_{ARM}.json")
        rec = audit_rec72(tag)
        flags, det = [], {}
        if rec and (rec.get("d2_one_minus_spearman", 0) > D2_CAP * 1.000001
                    or rec.get("d1_mean_rel_err", 0) > D1_CAP * 1.000001):
            flags.append("audit_over_cap")
        if q.get("model_utility") is not None and b["util_pub"] is not None \
                and q["model_utility"] < 0.8 * b["util_pub"]:
            flags.append("utility_collapsed")
        for name, _inc, _why in PROTOCOLS:
            _lo, hi, n = bands[name]
            o, fa = separation(rec, hi) if (rec and n) else ([], {})
            det[name] = dict(separated_by=o, factors=fa or None)
        print(f"───── {tag} ─────")
        print(f"  unconstrained  dR={b['dR_pub']:+.4f}")
        print(f"  {ARM:>13s}  dR={d:+.4f}  share={share:+.3f}"
              f"  utility {q.get('model_utility', float('nan')):.3f}"
              + (("  [" + ", ".join(flags) + "]") if flags else ""))
        if b["dR_ref_joint"] is not None:
            print(f"  {'reference':>13s}  dR={b['dR_ref_joint']:+.4f}  (E85 {REF_ARM}, same caps)")
        for name, _inc, _why in PROTOCOLS:
            fa, o = det[name]["factors"], det[name]["separated_by"]
            if fa:
                print(f"  {name:>13s}: " + "  ".join(f"{k} x{v:.3g}" + ("*" if k in o else "")
                                                    for k, v in fa.items())
                      + f"   -> {', '.join(o) if o else 'NOTHING, unflagged'}")
        out["cells"][tag] = dict(
            status="ok", dR=d, share=share, dR_unconstrained=b["dR_pub"],
            dR_reference_joint=b["dR_ref_joint"], utility=q.get("model_utility"),
            noise_ratio=st.get("noise_ratio"), flags=flags,
            audit=({k: rec.get(k) for k in DSTATS} if rec else None), detection=det)
        if share is not None and "audit_over_cap" not in flags:
            out["verdicts"][tag] = ("tolerance_bounds_public_attacker" if share <= SHARE_LO else
                                    "public_attacker_evades" if share >= SHARE_HI else
                                    "tolerance_costs_public_attacker")
        print()

    if out["verdicts"]:
        print("verdict per cell:")
        for tag, v in out["verdicts"].items():
            print(f"  {tag:14s} {v}")
    p = ROOT / "results" / "e88_verdict.json"
    p.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
