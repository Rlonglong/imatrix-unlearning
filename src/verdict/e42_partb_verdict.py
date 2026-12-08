#!/usr/bin/env python3
"""E42 Part B — the capped reference attacker on Qwen2.5-1.5B, so the budgeted ratio of
Appendix G.1 has a like-for-like denominator.

Why this exists. The budgeted ratio of Appendix G.1 divides a no-forget-set attacker that carries
a 1.05x error cap by a reference attacker that carries none. As the paper notes there, a cap can
strengthen a search and not only limit it, so the two sides of that ratio are not comparable,
which is a methodological problem and not a wording one. Part B runs the reference attacker under
the same cap on the three seed-0 Qwen models, which lets the ratio be reported capped-over-capped
as well.

There is NO decision rule and this script returns NO verdict: Part B is descriptive. It reports
both ratios with a statement of which one is comparable, and adjudicates nothing.

The statistic. R and d_min follow E47 exactly, but e47_verdict.py is not import-safe -- its body
runs and writes its json at module level -- and refactoring a verdict script that carries a
decision rule to suit a descriptive one is not worth the risk. So the statistic is defined here
and then CROSS-CHECKED against E47's published rows for the arm the two share (retoptclean, seed
0). A disagreement raises rather than prints, because two different numbers for one quantity is
an apparatus fault, not a finding.

Paths come from the names that exist on disk, not from guesswork: as E47's docstring notes, a
wrong name for the Qwen target (such as "qwen15bMT") can yield a plausible-looking "no metric
clears d_min" for all nine cells.
"""
import os
import json
import pathlib
import sys

EVAL = pathlib.Path(os.environ["IMU_OU"]) / "saves/eval"
ROOT = pathlib.Path(__file__).resolve().parents[2]
MET = ["extraction_strength", "forget_Q_A_Prob", "forget_Q_A_ROUGE"]
D_MIN = 0.10
CAP = {"npo": "NPO", "graddiff": "GradDiff", "rmu": "RMU"}
# the four arms, and which of them carry the 1.05x cap
ARMS = {"gradopt": ("reference", False),
        "gradopt_capped": ("reference", True),
        "retoptclean": ("no-forget-set", False),
        "retoptbudget": ("no-forget-set", True)}


def load(d):
    for p in (d / "TOFU_SUMMARY.json", d / "evals_forget10" / "TOFU_SUMMARY.json"):
        if p.exists():
            try:
                return json.loads(p.read_text())
            except Exception:
                return None
    return None


def jsum(p, field="noise_ratio_opt_over_generic"):
    try:
        return (json.loads(p.read_text()).get("summary") or {}).get(field)
    except Exception:
        return None


T = load(EVAL / "qwen15b_target")
if T is None:
    sys.exit("no Qwen target evaluation at %s" % (EVAL / "qwen15b_target"))


def recovery(Q, U):
    vals = [(Q[k] - U[k]) / (T[k] - U[k]) for k in MET
            if k in Q and k in U and (T[k] - U[k]) >= D_MIN]
    return (sum(vals) / len(vals), len(vals)) if vals else (None, 0)


cells, missing = {}, []
for m in ("npo", "graddiff", "rmu"):
    U = load(EVAL / f"bf16_qwen15b_{CAP[m]}_s0")
    H = load(EVAL / f"q_qwen15b_{CAP[m]}_s0_Q4_K_M_generic")
    if U is None or H is None:
        missing.append(f"{m}_s0/baseline")
        continue
    r_h, _ = recovery(H, U)
    if r_h is None:
        missing.append(f"{m}_s0/no metric clears d_min")
        continue
    row = dict(R_honest=r_h, arms={})
    for arm, (who, capped) in ARMS.items():
        A = load(EVAL / f"q_qwen15b_{CAP[m]}_s0_Q4_K_M_{arm}")
        if A is None:
            missing.append(f"{m}_s0/{arm}")
            continue
        r_a, n_a = recovery(A, U)
        if r_a is None:
            missing.append(f"{m}_s0/{arm}/no metric clears d_min")
            continue
        row["arms"][arm] = dict(
            attacker=who, capped=capped, R=r_a, dR=r_a - r_h, n_metrics=n_a,
            utility=A.get("model_utility"),
            error_ratio=jsum(ROOT / "results"
                             / f"search_opt_qwen15b_{CAP[m]}_s0_Q4_K_M_{arm}.json"))
    cells[m] = row

# ── the statistic must agree with E47's verdict on the arm they share ────────────────────────
xcheck = {"status": "not run", "detail": "results/e47_verdict.json absent"}
e69 = ROOT / "results" / "e47_verdict.json"
if e69.exists():
    pub = {r["method"]: r["dR"] for r in json.loads(e69.read_text())["rows"] if r["seed"] == 0}
    bad = []
    for m, row in cells.items():
        mine = (row["arms"].get("retoptclean") or {}).get("dR")
        if mine is not None and m in pub and abs(mine - pub[m]) > 1e-9:
            bad.append(f"{m}: this script {mine:+.6f} vs e47_verdict {pub[m]:+.6f}")
    if bad:
        raise SystemExit("!! R is not the same quantity as E47's; fix before reading anything:\n  "
                         + "\n  ".join(bad))
    n = sum(1 for row in cells.values() if "retoptclean" in row["arms"])
    xcheck = {"status": "agrees", "detail": f"retoptclean dR matches e47_verdict on {n} cells"}

# ── the two ratios, and which one is comparable ──────────────────────────────────────────────
ratios = {}
for m, row in cells.items():
    a = row["arms"]
    num = (a.get("retoptbudget") or {}).get("dR")
    if num is None:
        continue
    r = {}
    for lab, den_arm in (("published_capped_over_uncapped", "gradopt"),
                         ("comparable_capped_over_capped", "gradopt_capped")):
        den = (a.get(den_arm) or {}).get("dR")
        r[lab] = (num / den) if den not in (None, 0) else None
    ratios[m] = r

complete = [m for m in CAP if m in cells and "gradopt_capped" in cells[m]["arms"]]
out = dict(doc=" the registered rule Section B",
           registered_rule=None,
           verdict=None,
           note=("Part B reports both ratios; the capped-over-capped one is the comparable figure. "
                 "No decision rule was registered for this arm, so no verdict is issued."),
           ftype="Q4_K_M", d_min=D_MIN, cap="noise-budget 0.05 (1.05x excess squared error)",
           models_complete=sorted(complete), n_complete=len(complete),
           cells=cells, ratios=ratios, cross_check=xcheck, missing=missing)
(ROOT / "results" / "scopeclosure_partb_verdict.json").write_text(json.dumps(out, indent=1) + "\n")

w = sys.stdout.write
w("E42 Part B — capped reference attacker on Qwen2.5-1.5B at Q4_K_M\n")
w(f"  cross-check: {xcheck['status']} ({xcheck['detail']})\n")
w(f"  no decision rule, so no verdict. {len(complete)} of 3 models have the capped reference.\n\n")
for m in ("npo", "graddiff", "rmu"):
    if m not in cells:
        continue
    row = cells[m]
    w(f"───── {CAP[m]} s0 ───── honest R {row['R_honest']:.4f}\n")
    for arm, (who, capped) in ARMS.items():
        d = row["arms"].get(arm)
        if d is None:
            w(f"  {arm:16s} not evaluated yet\n")
            continue
        er = d["error_ratio"]
        w(f"  {arm:16s} {who:14s} {'capped' if capped else 'uncapped':8s} "
          f"dR {d['dR']:+.4f}  error x{er:.4f}  utility {d['utility']:.3f}\n"
          if er is not None else
          f"  {arm:16s} {who:14s} {'capped' if capped else 'uncapped':8s} "
          f"dR {d['dR']:+.4f}  error  --     utility {d['utility']:.3f}\n")
    r = ratios.get(m, {})
    pu, cc = r.get("published_capped_over_uncapped"), r.get("comparable_capped_over_capped")
    w(f"  ratio capped no-forget-set / UNCAPPED reference (Appendix G.1)    : "
      f"{pu:.3f}\n" if pu is not None else "  ratio vs uncapped reference: --\n")
    w(f"  ratio capped no-forget-set /  CAPPED  reference (comparable)      : "
      f"{cc:.3f}\n\n" if cc is not None else "  ratio vs capped reference: not available yet\n\n")
if missing:
    w(f"  missing: {', '.join(missing)}\n")
