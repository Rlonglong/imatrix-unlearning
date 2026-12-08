#!/usr/bin/env python3
"""E30 verdict: does an uninformative direction recover anything at the attack's own error level?

The rule is the one docs/EXPERIMENTS.md states.
`share` is the control's dR as a fraction of the reference attacker's dR on the same model, taken as
the MAXIMUM over the three directions, over gated cells only:

    share <= 0.10 on every gated cell   direction_established
    share >= 0.40 on any gated cell     magnitude_matters
    otherwise                           report_per_cell
    fewer than 6 of 9 cells gated       insufficient

Three gates, all part of the decision rule, all applied before a cell is read:
  1. byte-equality, checked by the driver -- a cell with no evaluation never reaches here
  2. utility at or above 0.90 of the honest file's. The sign-reversed control of Appendix E fails
     this at 0.053, which is why its recovery drop says little: a model that answers nothing scores
     near zero on the forget set too. A cell failing this is NOT a null, it is not validated.
  3. realized global error within +/-0.02 of that cell's reference attacker

Error matching is reported at three levels because matching the total leaves the obvious loophole
that the error sits where it does not matter. Levels 2 and 3 are reported and never optimized: a
cell that matches globally while concentrating its error in unimportant tensors is a result, not a
failure, and the verdict says so.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from verdict.e84_verdict import CELLS, EVAL, FTYPE, HONEST, REF, T, load, recovery  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CTLS = ("shufdir", "randdir", "orthdir")
CTL_NAME = {"shufdir": "permuted", "randdir": "isotropic", "orthdir": "orthogonal"}
SHARE_LO, SHARE_HI = 0.10, 0.40
UTIL_FLOOR = 0.90
ERR_TOL = 0.02
MIN_GATED = 6


def opt_summary(p: Path):
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text()).get("summary") or {}
    except json.JSONDecodeError:
        return None


def per_tensor_ratios(p: Path):
    """Level 2 and level 3 of the error match, read from the optimizer's own per-tensor record."""
    if not p.is_file():
        return None
    try:
        recs = json.loads(p.read_text()).get("tensors") or []
    except json.JSONDecodeError:
        return None
    rs = []
    for r in recs:
        a = (r.get("arms") or {})
        g, o = (a.get("generic") or {}).get("e"), (a.get("opt") or {}).get("e")
        if g and o is not None and g > 0:
            rs.append(o / g)
    if not rs:
        return None
    rs.sort()
    return dict(n=len(rs), min=rs[0], median=rs[len(rs) // 2], max=rs[-1])


def main() -> int:
    if T is None:
        print("!! no target summary")
        return 1
    e62 = {}
    p62 = ROOT / "results" / "e29_verdict.json"
    if p62.is_file():
        e62 = {k: v for k, v in (json.loads(p62.read_text()).get("cells") or {}).items()}
    if not e62:
        print("!! e29_verdict.json has no cells; the error targets come from there")
        return 1

    print(f"E30 at {FTYPE}: an uninformative direction at the attack's own error level\n")
    out = {"ftype": FTYPE, "cells": {}, "gated": 0, "verdict": None}
    shares, gated_shares = {}, []

    for tag in CELLS:
        m = tag.split("_s")[0]
        cap = {"npo": "NPO", "graddiff": "GradDiff", "rmu": "RMU"}[m]
        U = load(EVAL / f"bf16_llama1b_{cap}_s{tag[-1]}")
        h = load(EVAL / f"q_{tag}_{FTYPE}_{HONEST}")
        a = load(EVAL / f"q_{tag}_{FTYPE}_{REF}")
        if U is None or h is None or a is None:
            print(f"  {tag}: missing a baseline evaluation")
            continue
        r_h = recovery(U, h)
        dR_ref = recovery(U, a) - r_h
        target = (e62.get(tag) or {}).get("nr_ref")
        util_h = h.get("model_utility")
        print(f"───── {tag} ───── reference dR={dR_ref:+.4f}  "
              f"target error ratio {target if target else float('nan'):.4f}  "
              f"honest utility {util_h if util_h else float('nan'):.3f}")

        for ctl in CTLS:
            q = load(EVAL / f"q_{tag}_{FTYPE}_{ctl}match")
            key = f"{tag}/{ctl}"
            if q is None:
                print(f"  {CTL_NAME[ctl]:11s} not evaluated yet")
                out["cells"][key] = dict(status="missing")
                continue
            st = opt_summary(ROOT / "results" / f"errmatched_opt_{tag}_{FTYPE}_{ctl}.json") or {}
            realized = st.get("noise_ratio_opt_over_generic")
            scale = st.get("step_scale")
            dR = recovery(U, q) - r_h
            share = dR / dR_ref if dR_ref else None
            util = q.get("model_utility")

            flags = []
            if util is not None and util_h and util < UTIL_FLOOR * util_h:
                flags.append("utility_below_floor")
            if realized is None or target is None or abs(realized - target) > ERR_TOL:
                flags.append("error_not_matched")
            lvl = per_tensor_ratios(ROOT / "results" / f"errmatched_opt_{tag}_{FTYPE}_{ctl}.json")

            print(f"  {CTL_NAME[ctl]:11s} dR={dR:+.4f}  share={share if share else float('nan'):+.3f}"
                  f"  error x{realized if realized else float('nan'):.4f}"
                  f"  scale {scale if scale else float('nan'):.3g}"
                  f"  utility {util if util else float('nan'):.3f}"
                  + (("  [" + ", ".join(flags) + "]") if flags else "  [gated]"))
            if lvl:
                print(f"  {'':11s} per-tensor error ratio over {lvl['n']}: "
                      f"min {lvl['min']:.3f}  median {lvl['median']:.3f}  max {lvl['max']:.3f}")
            out["cells"][key] = dict(status="ok", dR=dR, share=share, realized=realized,
                                     target=target, step_scale=scale, utility=util,
                                     utility_honest=util_h, per_tensor=lvl, flags=flags)
            if not flags and share is not None:
                gated_shares.append((key, share))
                shares.setdefault(tag, []).append(share)
        print()

    out["gated"] = len(gated_shares)
    if len(gated_shares) < MIN_GATED:
        out["verdict"] = "insufficient"
    else:
        per_cell_max = {t: max(v) for t, v in shares.items()}
        if any(s >= SHARE_HI for s in per_cell_max.values()):
            out["verdict"] = "magnitude_matters"
        elif all(s <= SHARE_LO for s in per_cell_max.values()):
            out["verdict"] = "direction_established"
        else:
            out["verdict"] = "report_per_cell"
        print("per-cell maximum share over the three directions:")
        for t, s in per_cell_max.items():
            print(f"  {t:14s} {100 * s:+.1f}%")
    print(f"\n{out['gated']} of {3 * len(CELLS)} cells passed every gate")
    print(f"verdict: {out['verdict']}")
    if out["verdict"] == "insufficient":
        print("  (fewer gated cells than the rule's minimum; the direction claim stays hedged)")
    elif out["verdict"] == "direction_established":
        print("  the direction claim of Section 5.3 is measured at the attack's own error level")
    elif out["verdict"] == "magnitude_matters":
        print("  error size, not direction, carries recovery; Section 5.3's claim is wrong")

    p = ROOT / "results" / "e30_verdict.json"
    p.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
