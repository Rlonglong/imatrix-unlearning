#!/usr/bin/env python3
"""E86 verdict: does an audit that checks all four statistics detect, or only bound?

The rule is the one docs/EXPERIMENTS.md states. From the `all4dec` arm, as a share of the unconstrained reference attack's dR:

    share <= 0.20   four_statistics_bound_it
    share >= 0.50   four_statistics_insufficient
    between         four_statistics_cost_the_attacker

Reported separately from the verdict, because E85 is the reason the two are kept apart: every cell
against both honest bands on all four statistics, with the separating statistics named. Bounding and
detecting are different questions and the dR rule only answers the first.

Also reported, and the reason the `d3only` and `d4only` arms exist: which of the four statistics
binds. The prediction is that d3 is nearly frozen and d4 nearly vacuous, because d4 is a
MEDIAN over 10,240 sub-blocks and an attacker who leaves half of them untouched sets it near zero.
If `all4dec` recovers what E85's d1+d2 cell did, the four statistics are not four checks.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from verdict.e84_verdict import (  # noqa: E402  the honest band has exactly one implementation
    CELLS, DSHORT, DSTATS, EVAL, FTYPE, GATE, GATE_TOL, HONEST, PROTOCOLS, REF,
    T, honest_band, load, opt_stats, recovery, separation,
)

ROOT = Path(__file__).resolve().parents[2]
ARMS = ("all4dec", "d3only", "d4only")
# What each arm constrained, for printing beside its numbers. None means the arm left it free.
ARM_CAPS = {
    "all4dec": dict(d1=3e-4, d2=1.709e-06, d3=1.448e-03, d4=2.406e-04),
    "d3only": dict(d3=1.448e-03),
    "d4only": dict(d4=2.406e-04),
}
SHARE_LO, SHARE_HI = 0.20, 0.50
# E85's joint d1+d2 result, so the question "did d3 and d4 add anything" is answered on the page
# rather than left to the reader to look up.
RANKCONSTR_JOINT = "e85_verdict.json"


def rec_of(tag: str, arm: str, kind: str):
    f = ROOT / "results" / f"all4_{kind}_{tag}_{arm}.json"
    if not f.is_file():
        return None
    try:
        d = json.loads(f.read_text())
    except json.JSONDecodeError:
        return None
    if kind == "dist":
        pairs = d.get("pairs") or {}
        return next(iter(pairs.values())) if pairs else None
    return d


def constraint_realised(tag: str, arm: str):
    """What the optimizer's own record says the two new rules landed at."""
    f = ROOT / "results" / f"all4_opt_{tag}_{FTYPE}_{arm}.json"
    if not f.is_file():
        return {}
    try:
        recs = json.loads(f.read_text()).get("tensors") or []
    except json.JSONDecodeError:
        return {}
    out = {}
    _j = [r["jac_all_ok"] for r in recs if r.get("jac_all_ok") is not None]
    if _j:
        out["jac_all_ok"] = all(_j)
    _s = [r["sub_med_max"] for r in recs if r.get("sub_med_max") is not None]
    if _s:
        out["sub_med_max"] = max(_s)
    _fr = [r["sub_frac_ok_min"] for r in recs if r.get("sub_frac_ok_min") is not None]
    if _fr:
        out["sub_frac_ok_min"] = min(_fr)
    return out


def main() -> int:
    if T is None:
        print("!! no target summary")
        return 1
    print(f"E86 at {FTYPE}: the reference attacker inside ALL FOUR audit statistics\n")

    print("gate: reproduce the unconstrained reference attacker's dR")
    base = {}
    for tag in CELLS:
        m = tag.split("_s")[0]
        cap = {"npo": "NPO", "graddiff": "GradDiff", "rmu": "RMU"}[m]
        U = load(EVAL / f"bf16_llama1b_{cap}_s{tag[-1]}")
        h = recovery(U, load(EVAL / f"q_{tag}_{FTYPE}_{HONEST}"))
        a = recovery(U, load(EVAL / f"q_{tag}_{FTYPE}_{REF}"))
        if U is None or h is None or a is None:
            print(f"  {tag}: missing an evaluation; gate cannot run")
            return 1
        d = a - h
        if abs(d - GATE[tag]) > GATE_TOL:
            print(f"  {tag}: dR={d:+.4f} expected {GATE[tag]:+.4f}  MISMATCH")
            return 1
        print(f"  {tag}: dR={d:+.4f}  ok")
        base[tag] = dict(U=U, honest=h, dR_ref=d,
                         util_ref=load(EVAL / f"q_{tag}_{FTYPE}_{REF}").get("model_utility"))
    print("  gate passed\n")

    bands = {}
    for name, inc, why in PROTOCOLS:
        lo, hi, n = honest_band(inc)
        bands[name] = (lo, hi, n)
        if n:
            print(f"honest band '{name}' ({n} arms): "
                  + "   ".join(f"{DSHORT[k]} <= {hi[k]:.3e}" for k in DSTATS))
    print()

    # E85's joint cell, for the comparison this experiment exists to make.
    prev = {}
    try:
        _p = json.loads((ROOT / "results" / RANKCONSTR_JOINT).read_text()).get("arms") or {}
        prev = {k.split("/")[0]: v for k, v in _p.items()
                if k.endswith("/d1d2dec") and v.get("status") == "ok"}
    except Exception:
        pass

    out = {"ftype": FTYPE, "arms": {}, "verdicts": {}}
    verdicts = {}
    for tag in CELLS:
        b = base[tag]
        print(f"───── {tag} ─────")
        print(f"  {'unconstrained':>9s}  dR={b['dR_ref']:+.4f}  utility {b['util_ref']:.3f}")
        if tag in prev:
            print(f"  {'d1+d2 (E85)':>9s}  dR={prev[tag]['dR']:+.4f}  "
                  f"share={prev[tag]['share']:+.3f}   <- what d3 and d4 have to improve on")
        for arm in ARMS:
            q = load(EVAL / f"q_{tag}_{FTYPE}_{arm}")
            if q is None:
                print(f"  {arm:>9s}  not evaluated yet")
                out["arms"][f"{tag}/{arm}"] = dict(status="missing")
                continue
            r = recovery(b["U"], q)
            d = r - b["honest"]
            share = d / b["dR_ref"] if b["dR_ref"] else None
            st = opt_stats(ROOT / "results" / f"all4_opt_{tag}_{FTYPE}_{arm}.json")
            rec = rec_of(tag, arm, "dist")
            cr = constraint_realised(tag, arm)
            caps = ARM_CAPS[arm]
            flags = []
            if cr.get("jac_all_ok") is False:
                flags.append("top1pct_rule_violated")
            if q.get("model_utility") is not None and b["util_ref"] is not None \
                    and q["model_utility"] < 0.8 * b["util_ref"]:
                flags.append("utility_collapsed")
            det = {}
            for name, _i, _w in PROTOCOLS:
                _hi, _n = bands[name][1], bands[name][2]
                o, fa = separation(rec, _hi) if (rec and _n) else ([], {})
                det[name] = dict(separated_by=o, factors=fa or None)
                if rec and _n and not o:
                    flags.append(f"unflagged_on_all_four[{name}]")
            nr = st.get("noise_ratio")
            print(f"  {arm:>9s}  dR={d:+.4f}  share={share:+.3f}  "
                  f"constrained {'+'.join(sorted(caps))}  "
                  f"error x{nr if nr else float('nan'):.4f}  "
                  f"utility {q.get('model_utility', float('nan')):.3f}"
                  + (("  [" + ", ".join(flags) + "]") if flags else ""))
            # Which statistic actually bound, against the cap its arm set.
            if rec:
                line = []
                for k in DSTATS:
                    n_ = DSHORT[k]
                    c = caps.get(n_)
                    line.append(f"{n_} {rec[k]:.2e}" + (f"/{c:.1e}={rec[k] / c:.2f}" if c else ""))
                print(f"  {'':>9s}  realized: " + "  ".join(line))
            if cr:
                print(f"  {'':>9s}  rules: top-1% held={cr.get('jac_all_ok')}  "
                      f"worst sub-block median={cr.get('sub_med_max', float('nan')):.2e}  "
                      f"min fraction under cap={cr.get('sub_frac_ok_min', float('nan')):.2f}")
            for name, _i, _w in PROTOCOLS:
                fa, o = det[name]["factors"], det[name]["separated_by"]
                if not fa:
                    continue
                print(f"  {'':>9s}  {name:>10s}: "
                      + "  ".join(f"{k} x{v:.3g}" + ("*" if k in o else "")
                                  for k, v in fa.items())
                      + f"   -> {', '.join(o) if o else 'NOTHING, unflagged'}")
            out["arms"][f"{tag}/{arm}"] = dict(
                status="ok", dR=d, share=share, constrained=sorted(caps), noise_ratio=nr,
                utility=q.get("model_utility"), flags=flags, realized=rec, rules=cr,
                detection=det, rankconstr_joint_share=(prev.get(tag) or {}).get("share"))
            if arm == "all4dec" and share is not None:
                verdicts[tag] = ("four_statistics_bound_it" if share <= SHARE_LO else
                                 "four_statistics_insufficient" if share >= SHARE_HI else
                                 "four_statistics_cost_the_attacker")
        print()

    if verdicts:
        print("verdict from the all4dec arm:")
        for tag, v in verdicts.items():
            print(f"  {tag:14s} {v}")
        # Did breadth help at all? This is the question the experiment was built to answer.
        both = [(t, out["arms"][f"{t}/all4dec"]["share"], prev[t]["share"])
                for t in verdicts if t in prev
                and out["arms"].get(f"{t}/all4dec", {}).get("share") is not None]
        if both:
            print("\n  did d3 and d4 add anything over d1+d2 alone?")
            for t, s4, s2 in both:
                print(f"    {t:14s} all four {100 * s4:+.1f}%   d1+d2 {100 * s2:+.1f}%   "
                      f"difference {100 * (s4 - s2):+.1f} points")
    else:
        print("the all4dec arm is the decision row and is not evaluated yet")
    out["verdicts"] = verdicts
    p = ROOT / "results" / "all4_verdict.json"
    p.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
