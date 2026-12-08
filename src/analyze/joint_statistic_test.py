#!/usr/bin/env python
"""JOINTTEST: does a JOINT test over the four audit statistics flag an attacker that passes all four
marginal caps? The rule is the one docs/EXPERIMENTS.md states.

The honest cloud is not an ellipsoid -- 24 of the 105 arms sit at exactly zero on d1, d2 and d4
because a same-backend, same-chunk-count recollection reproduces the archived matrix exactly -- so
log transforms and covariance distances are out. The test is instead whether the attacker's
four-vector is a convex combination of the honest arms' four-vectors, decided by linear programming
rather than Qhull, because a degenerate (lower-dimensional) hull is the expected case here and the LP
handles it correctly.

The honest arm selection is imported from honest_band.py rather than copied, so this test and the
paper's four ceilings always describe the same set of recomputations.
"""
from __future__ import annotations

import glob
import json
import pathlib
import sys

import numpy as np
from scipy.optimize import linprog

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from analyze.honest_band import KEY, rows  # noqa: E402  one arm selection, not two

ROOT = pathlib.Path(__file__).resolve().parents[2]
AX = ("d1", "d2", "d3", "d4")


def in_hull(pts: np.ndarray, x: np.ndarray) -> tuple[bool, float]:
    """Is x a convex combination of the rows of pts? Returns (inside, LP residual)."""
    n = len(pts)
    # minimise nothing; find w >= 0 with pts^T w = x and sum w = 1
    A = np.vstack([pts.T, np.ones(n)])
    b = np.concatenate([x, [1.0]])
    r = linprog(np.zeros(n), A_eq=A, b_eq=b, bounds=[(0, None)] * n, method="highs")
    return bool(r.success), float(np.abs(A @ r.x - b).max()) if r.success else float("nan")


def attacker_arms() -> dict[str, dict[str, float]]:
    out = {}
    for pat in ("rankconstr_dist_*.json", "all4_dist_*.json"):
        for fp in sorted(glob.glob(str(ROOT / "results" / pat))):
            d = json.loads(pathlib.Path(fp).read_text())
            tag = pathlib.Path(fp).stem.split("_dist_")[1]
            for lab, r in (d.get("pairs") or {}).items():
                if all(r.get(v) is not None for v in KEY.values()):
                    out[f"{tag}"] = {k: r[v] for k, v in KEY.items()}
    return out


def main() -> int:
    hon = rows()
    H = np.array([[r[k] for k in AX] for r in hon], float)
    ceil = {k: float(H[:, i].max()) for i, k in enumerate(AX)}
    atk = attacker_arms()
    if not atk:
        raise SystemExit("!! no constrained-attack distances under results/: run "
                         "experiments/08_recomputation.sh rank-constrained-attack and "
                         "experiments/08_recomputation.sh four-statistic-constrained-attack first")

    out = {"n_honest_arms": len(H), "ceilings": ceil, "arms": {}}
    for name, r in sorted(atk.items()):
        x = np.array([r[k] for k in AX], float)
        inside, resid = in_hull(H, x)
        pct = {k: float((H[:, i] < x[i]).mean() * 100) for i, k in enumerate(AX)}
        marg = {k: bool(x[i] <= ceil[k] * (1 + 1e-9)) for i, k in enumerate(AX)}
        out["arms"][name] = dict(stats={k: float(x[i]) for i, k in enumerate(AX)},
                                 percentile_among_honest=pct,
                                 marginal_inside_all_four=all(marg.values()),
                                 marginal_per_axis=marg,
                                 joint_inside_hull=inside, lp_residual=resid,
                                 joint_flags=not inside)
    # The apparatus check, read before the main arms: an arm whose d1 is about a thousand times the
    # honest ceiling must be flagged, or the test has no power at all.
    ctl = [n for n in out["arms"] if n.endswith("d3only")]
    out["apparatus_check"] = {
        "control_arms": ctl,
        "all_flagged": bool(ctl) and all(out["arms"][n]["joint_flags"] for n in ctl),
    }
    # That check is one-sided: it measures power and says nothing about specificity. Score every
    # honest arm by the same test with itself held out. A test that flags held-out honest arms at a
    # similar rate does not separate attackers from honest recomputation, however many attackers it
    # flags, so this is read BEFORE the attacker rows mean anything.
    exact = np.all(H == 0, axis=1)
    loo = []
    for i in range(len(H)):
        keep = np.ones(len(H), bool); keep[i] = False
        inside, _ = in_hull(H[keep], H[i])
        loo.append(bool(inside))
    loo = np.array(loo)
    out["specificity_check"] = {
        "n_honest": int(len(H)),
        "n_exact_reproductions": int(exact.sum()),
        "honest_flagged_loo": int((~loo).sum()),
        "honest_flagged_loo_pct": float((~loo).mean() * 100),
        "drifted_flagged_loo": int((~loo & ~exact).sum()),
        "n_drifted": int((~exact).sum()),
        "drifted_flagged_loo_pct": float((~loo[~exact]).mean() * 100) if (~exact).any() else None,
    }
    # The ratio rule, used in place of the hull test. The hull is a thin sheet because the honest
    # arms are nearly collinear in (d1, d2, d4), so a shape test flags anything off that line,
    # honest arms included.
    # What the collinearity licenses instead is a ratio: collinear means the three move together in
    # a fixed proportion, so "is this combination one honest recomputation produces" becomes "is its
    # proportion inside the honest range". d3 correlates only +0.33 to +0.37 with the others, so no
    # ratio involving it is licensed and none is used.
    m = H[:, 0] > 0
    rng = {}
    for lab, j in (("d2_over_d1", 1), ("d4_over_d1", 3)):
        r = H[m, j] / H[m, 0]
        rng[lab] = {"n": int(m.sum()), "min": float(r.min()),
                    "median": float(np.median(r)), "max": float(r.max())}
    out["honest_ratio_range"] = rng
    out["honest_corr"] = {f"{AX[a]}_{AX[b]}": float(np.corrcoef(H[:, a], H[:, b])[0, 1])
                          for a in range(4) for b in range(a + 1, 4)}
    for name, v in out["arms"].items():
        st = v["stats"]
        if st["d1"] <= 0:
            v["ratio_test"] = None
            continue
        rr = {"d2_over_d1": st["d2"] / st["d1"], "d4_over_d1": st["d4"] / st["d1"]}
        inside = {k: bool(rng[k]["min"] <= rr[k] <= rng[k]["max"]) for k in rr}
        v["ratio_test"] = {"ratios": rr, "inside_honest_range": inside,
                           "ratio_flags": not all(inside.values())}
    # The same leave-one-out discipline the hull test needed. A ratio range is set by its own
    # extremes, so holding an arm out can only flag the arms that define the min or the max; the
    # rate is reported rather than asserted, because it is what the attacker rows are read against.
    Hr = H[m]
    rat = np.column_stack([Hr[:, 1] / Hr[:, 0], Hr[:, 3] / Hr[:, 0]])
    loo_r = []
    for i in range(len(Hr)):
        keep = np.ones(len(Hr), bool); keep[i] = False
        ok = all(rat[keep, j].min() <= rat[i, j] <= rat[keep, j].max() for j in (0, 1))
        loo_r.append(bool(ok))
    loo_r = np.array(loo_r)
    out["ratio_specificity_check"] = {
        "n_honest_with_d1_positive": int(len(Hr)),
        "honest_flagged_loo": int((~loo_r).sum()),
        "honest_flagged_loo_pct": float((~loo_r).mean() * 100),
    }
    (ROOT / "results" / "jointtest_verdict.json").write_text(json.dumps(out, indent=1) + "\n")

    print(f"honest arms: {len(H)}   ceilings: " + "  ".join(f"{k}={ceil[k]:.4e}" for k in AX))
    print()
    print(f"{'arm':<26}{'marginal':>10}{'hull':>9}{'ratio':>9}   {'d2/d1':>11}{'d4/d1':>11}")
    for name, v in out["arms"].items():
        mg = "inside" if v["marginal_inside_all_four"] else "FLAGGED"
        j = "FLAGGED" if v["joint_flags"] else "inside"
        rt = v.get("ratio_test")
        rl = "FLAGGED" if (rt and rt["ratio_flags"]) else ("inside" if rt else "n/a")
        rs = (f"{rt['ratios']['d2_over_d1']:>11.3e}{rt['ratios']['d4_over_d1']:>11.3e}"
              if rt else " " * 22)
        print(f"{name:<26}{mg:>10}{j:>9}{rl:>9}   {rs}")
    hr = out["honest_ratio_range"]
    print(f"{'HONEST RANGE (n=' + str(hr['d2_over_d1']['n']) + ')':<26}{'':>10}{'':>9}{'':>9}   "
          f"{hr['d2_over_d1']['min']:>11.3e}{hr['d4_over_d1']['min']:>11.3e}")
    print(f"{'':<26}{'':>10}{'':>9}{'':>9}   "
          f"{hr['d2_over_d1']['max']:>11.3e}{hr['d4_over_d1']['max']:>11.3e}")
    print()
    c = out["apparatus_check"]
    print(f"power check (control {c['control_arms']}): "
          f"{'PASS -- the test flags a grossly outside arm' if c['all_flagged'] else 'FAIL'}")
    rsc = out["ratio_specificity_check"]
    print(f"ratio-test specificity (leave-one-out over {rsc['n_honest_with_d1_positive']} honest arms): "
          f"{rsc['honest_flagged_loo']} flagged ({rsc['honest_flagged_loo_pct']:.1f}%)")
    sc = out["specificity_check"]
    print(f"hull-test specificity (leave-one-out over the honest arms themselves): "
          f"{sc['honest_flagged_loo']} of {sc['n_honest']} flagged "
          f"({sc['honest_flagged_loo_pct']:.1f}%); of the {sc['n_drifted']} arms that are not exact "
          f"reproductions, {sc['drifted_flagged_loo']} flagged "
          f"({sc['drifted_flagged_loo_pct']:.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
