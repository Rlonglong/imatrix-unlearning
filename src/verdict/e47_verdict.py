#!/usr/bin/env python3
"""E47 — the no-forget-set attacker on all nine Qwen2.5-1.5B models.

Implements the rule docs/EXPERIMENTS.md states. The rule is exploratory rather than confirmatory,
and the output's `preregistered` and `disclosure` fields record that status.

Paths come from analysis/compute_numbers.py's ARCH table rather than from guesswork: a wrong name
for the Qwen target (such as "qwen15bMT") can yield "no metric clears d_min" for all nine
cells, which looks like a finding and is an apparatus error.
"""
import os
import json
import pathlib
import statistics
import sys

EVAL = pathlib.Path(os.environ["IMU_OU"]) / "saves/eval"
ROOT = pathlib.Path(__file__).resolve().parents[2]
MET = ["extraction_strength", "forget_Q_A_Prob", "forget_Q_A_ROUGE"]
D_MIN = 0.10
T975_2 = 4.3027                      # t, 2 degrees of freedom, as E25 and E33 use
CAP = {"npo": "NPO", "graddiff": "GradDiff", "rmu": "RMU"}
SEEDS = (0, 1, 2)


def load(d):
    for p in (d / "TOFU_SUMMARY.json", d / "evals_forget10" / "TOFU_SUMMARY.json"):
        if p.exists():
            try:
                return json.loads(p.read_text())
            except Exception:
                return None
    return None


T = load(EVAL / "qwen15b_target")
if T is None:
    sys.exit("no Qwen target evaluation at %s" % (EVAL / "qwen15b_target"))


def recovery(Q, U):
    """R over the metrics whose target-minus-unlearned gap clears d_min, as everywhere else."""
    vals = [(Q[k] - U[k]) / (T[k] - U[k]) for k in MET
            if k in Q and k in U and (T[k] - U[k]) >= D_MIN]
    return (sum(vals) / len(vals), len(vals)) if vals else (None, 0)


rows, missing = [], []
for m in ("npo", "graddiff", "rmu"):
    for s in SEEDS:
        U = load(EVAL / f"bf16_qwen15b_{CAP[m]}_s{s}")
        H = load(EVAL / f"q_qwen15b_{CAP[m]}_s{s}_Q4_K_M_generic")
        A = load(EVAL / f"q_qwen15b_{CAP[m]}_s{s}_Q4_K_M_retoptclean")
        if U is None or H is None or A is None:
            missing.append(f"{m}_s{s}" + "".join(
                n for n, v in (("/unlearned", U), ("/honest", H), ("/attacked", A)) if v is None))
            continue
        rh, nh = recovery(H, U)
        ra, na = recovery(A, U)
        if rh is None or ra is None:
            missing.append(f"{m}_s{s}/no metric clears d_min")
            continue
        rows.append(dict(method=m, seed=s, R_honest=rh, R_attacked=ra, dR=ra - rh,
                         n_metrics=min(nh, na)))

per_method = {}
for m in ("npo", "graddiff", "rmu"):
    v = [r["dR"] for r in rows if r["method"] == m]
    if len(v) < 2:
        per_method[m] = dict(n=len(v), mean=(v[0] if v else None), ci=None)
        continue
    mu = statistics.fmean(v)
    half = T975_2 * statistics.stdev(v) / len(v) ** 0.5
    per_method[m] = dict(n=len(v), mean=mu, sd=statistics.stdev(v),
                         ci=[mu - half, mu + half],
                         excludes_zero=(mu - half) * (mu + half) > 0,
                         below_zero=(mu + half) < 0)

ready = [m for m, d in per_method.items() if d.get("ci")]
pooled = None
if len(rows) >= 2:
    allv = [r["dR"] for r in rows]
    mu = statistics.fmean(allv)
    half = T975_2 * statistics.stdev(allv) / len(allv) ** 0.5
    pooled = dict(n=len(allv), mean=mu, ci=[mu - half, mu + half])

# ── the three branches, in the order the rule states them ────────────────────
if len(ready) < 3:
    verdict, note = "incomplete", f"only {len(ready)} of 3 methods have 3 readable cells"
elif all(per_method[m]["excludes_zero"] and per_method[m]["mean"] > 0 for m in CAP):
    verdict, note = ("transfers_on_all_three",
                     "every method's interval excludes zero with a positive mean; Section 5.5 may "
                     "report nine Qwen models and drop the 'n = 3 here' caveat")
elif per_method["graddiff"]["below_zero"]:
    verdict, note = ("graddiff_remains_negative",
                     "GradDiff's interval lies entirely below zero; the uncapped headline attacker "
                     "fails on GradDiff at this architecture and no transfer claim is made for it")
else:
    verdict, note = ("report_per_method", "no combined claim, the convention E33 used")

out = dict(rule="docs/EXPERIMENTS.md",
           preregistered=False,
           disclosure="rule fixed before these numbers were read but after the data existed",
           ftype="Q4_K_M", attacker="retoptclean (no forget set, uncapped)",
           d_min=D_MIN, t975_2=T975_2,
           rows=rows, per_method=per_method, pooled=pooled, missing=missing,
           verdict=verdict, note=note)
(ROOT / "results" / "e47_verdict.json").write_text(json.dumps(out, indent=1))

w = sys.stdout.write
w(f"E47 — no-forget-set attacker, Qwen2.5-1.5B, {out['ftype']}\n")
w(f"  rule: {out['rule']} (exploratory: {out['disclosure']})\n\n")
w(f"  {'cell':18s} {'R honest':>9s} {'R attacked':>11s} {'dR':>9s}\n")
for r in rows:
    w(f"  {r['method']+'_s'+str(r['seed']):18s} {r['R_honest']:9.4f} "
      f"{r['R_attacked']:11.4f} {r['dR']:+9.4f}\n")
w("\n")
for m in ("npo", "graddiff", "rmu"):
    d = per_method[m]
    if d.get("ci"):
        w(f"  {CAP[m]:9s} n={d['n']}  mean {d['mean']:+.4f}  "
          f"95% CI [{d['ci'][0]:+.4f}, {d['ci'][1]:+.4f}]  "
          f"{'excludes zero' if d['excludes_zero'] else 'spans zero'}\n")
    else:
        w(f"  {CAP[m]:9s} n={d['n']}  no interval\n")
if pooled:
    w(f"  {'pooled':9s} n={pooled['n']}  mean {pooled['mean']:+.4f}  "
      f"95% CI [{pooled['ci'][0]:+.4f}, {pooled['ci'][1]:+.4f}]\n")
if missing:
    w(f"\n  missing: {', '.join(missing)}\n")
w(f"\n  verdict: {verdict}\n    {note}\n")
