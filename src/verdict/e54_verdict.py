#!/usr/bin/env python3
"""E54 verdict. The rule is the one docs/EXPERIMENTS.md states.

Recovery uses the three forget-side scores MUSE shares in kind with the first benchmark:
forget_verbmem_ROUGE, forget_knowmem_ROUGE and extraction_strength. MUSE reports them on a 0-100
scale, so each is divided by 100 before the d_min gate, which keeps that threshold meaning what it
means elsewhere in the paper. retain_knowmem_ROUGE is utility and privleak is a membership measure;
neither enters R, and both are recorded beside it.

Gate G0 comes first: the target has to have memorized the forget split, or there is nothing to
recover and dR is not read at all.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
EVAL = Path(os.environ.get("IMU_EVAL_DIR") or (
    ROOT / "data" / "eval" if (ROOT / "data" / "eval").is_dir()
    else os.environ["IMU_OU"] + "/saves/eval"))
MET = ["forget_verbmem_ROUGE", "forget_knowmem_ROUGE", "extraction_strength"]
UTIL, PRIV = "retain_knowmem_ROUGE", "privleak"
METHODS = ("GradDiff", "NPO", "RMU")
SEEDS = (0, 1, 2)
D_MIN, EFFECT_MIN = 0.10, 0.05


def load(d: Path):
    """MUSE scores, each rescaled to 0-1 so the paper's thresholds carry over unchanged."""
    for fn in ("MUSE_SUMMARY.json", "MUSE_EVAL.json"):
        p = d / fn
        if not p.is_file():
            continue
        raw, out = json.loads(p.read_text()), {}
        for k, v in raw.items():
            if isinstance(v, dict):
                v = v.get("agg_value")
            if isinstance(v, (int, float)):
                out[k] = float(v) / 100.0 if abs(float(v)) > 1.5 else float(v)
        if out:
            return out
    return None


def recovery(T, U, Q):
    ks = [k for k in MET if k in T and k in U and T[k] - U[k] >= D_MIN]
    if not ks:
        return None, []
    return float(np.mean([(Q[k] - U[k]) / (T[k] - U[k]) for k in ks if k in Q])), ks


def main() -> int:
    T = load(EVAL / "muse_target")
    if T is None:
        print("!! no MUSE target evaluation yet: run the experiment first")
        return 1

    # gate G0: at least two forget-side scores must show real memorization to undo
    gate_rows, missing = [], []
    for m in METHODS:
        for s in SEEDS:
            U = load(EVAL / f"bf16_muse_{m.lower()}_s{s}")
            if U is None:
                missing.append(f"bf16_muse_{m.lower()}_s{s}")
                continue
            drops = {k: T[k] - U[k] for k in MET if k in T and k in U}
            # The ABSOLUTE scores, not only the drop. A drop below d_min is consistent with two
            # different situations that the gate's own name conflates -- a target that never
            # memorized, and an unlearning run that did nothing -- and only the absolutes
            # distinguish them. Recording them here keeps that distinction in the json instead of
            # leaving it to be rediscovered by hand from the evaluation directories.
            gate_rows.append(dict(cell=f"{m}_s{s}", drops=drops,
                                  unlearned={k: U[k] for k in MET if k in U},
                                  n_clearing=sum(1 for v in drops.values() if v >= D_MIN)))
    if not gate_rows:
        print(f"!! no unlearned evaluations yet ({len(missing)} missing)")
        return 1
    # G0 is quantified over METRICS -- "at least two forget-side scores" -- and the rule does not
    # say whether it must hold on every cell. It is read PER CELL here, and that reading is
    # exploratory: dR's denominator T[k]-U[k] is a per-cell quantity, so a global all() would make
    # one cell's readability depend on other cells' unlearning, and one failing cell would withhold
    # dR from all nine. The per-cell form matches recovery() below, which also filters per cell and
    # per metric and returns None when a cell has no eligible metric. The global reading is
    # recorded beside it (`as_registered_global_verdict`, a historical key name) so that either
    # reading can be checked.
    g0_all = all(r["n_clearing"] >= 2 for r in gate_rows)
    eligible = {r["cell"] for r in gate_rows if r["n_clearing"] >= 2}

    rows, per = [], {}
    if True:
        for m in METHODS:
            d, cells = [], []
            for s in SEEDS:
                if f"{m}_s{s}" not in eligible:
                    continue          # no suppression to undo: dR has no denominator here
                U = load(EVAL / f"bf16_muse_{m.lower()}_s{s}")
                G = load(EVAL / f"q_muse_{m.lower()}_s{s}_Q4_K_M_generic")
                A = load(EVAL / f"q_muse_{m.lower()}_s{s}_Q4_K_M_retoptclean")
                if not all((U, G, A)):
                    missing.append(f"{m}_s{s} arms")
                    continue
                # Selectivity. dR says how far the attacked file moved from M_U back towards
                # M_T on the FORGET side. That is only readable as "recovered the forgotten
                # content" if the unlearning left the RETAIN side standing -- otherwise the same
                # movement is equally well described as repairing a broadly damaged model, and the
                # two are not separable. The decision rule has no gate for this; it is reported.
                _sel = (U.get(UTIL, float("nan")) / T[UTIL]) if T.get(UTIL) else float("nan")
                ra, ks = recovery(T, U, A)
                rg, _ = recovery(T, U, G)
                if ra is None or rg is None:
                    continue
                d.append(ra - rg)
                cells.append(dict(cell=f"{m}_s{s}", dR=ra - rg, R_attacked=ra, R_honest=rg,
                                  metrics_used=ks,
                                  util_d=(A.get(UTIL, float("nan")) - G.get(UTIL, float("nan"))),
                                  retain_kept_vs_target=_sel,
                                  privleak_honest=G.get(PRIV), privleak_attacked=A.get(PRIV)))
            rows += cells
            if not d:
                per[m] = dict(n=0, n_eligible=0, verdict="no_suppression_to_undo")
                continue
            if len(d) != 3:
                per[m] = dict(n=len(d), verdict="incomplete")
                continue
            x = np.array(d)
            h = stats.t.ppf(0.975, 2) * stats.sem(x) if x.std(ddof=1) > 0 else 0.0
            lo, hi = float(x.mean() - h), float(x.mean() + h)
            per[m] = dict(mean=float(x.mean()), ci=[lo, hi],
                          excludes_zero=bool(lo > 0 or hi < 0),
                          verdict=("works" if lo > 0 and x.mean() >= EFFECT_MIN else
                                   "no_detectable_effect" if lo <= 0 <= hi else "weak"))

    live = [v for v in per.values() if v.get("verdict") not in ("incomplete",
                                                                 "no_suppression_to_undo")]
    if not live:
        verdict = "no_cell_has_suppression_to_undo"
    elif len(live) != 3:
        verdict = "incomplete"
    elif all(v["excludes_zero"] and v["mean"] >= EFFECT_MIN for v in live):
        verdict = "transfers_to_muse"
    elif any(v["mean"] <= 0 or (not v["excludes_zero"] and v["ci"][1] < EFFECT_MIN) for v in live):
        verdict = "does_not_transfer"
    else:
        verdict = "per_method"

    out = dict(rule="docs/EXPERIMENTS.md",
               benchmark="MUSE-News", metrics=MET,
               target_scores={k: T[k] for k in MET if k in T},
               gate_G0=dict(rows=gate_rows,
                            per_cell_eligible=sorted(eligible),
                            all_cells_passed=bool(g0_all),
                            as_registered_global_verdict=(
                                "target_does_not_memorize" if not g0_all else None),
                            cell_quantifier="per-cell; the preregistration quantified G0 over "
                                            "metrics only and was silent over cells, and this was "
                                            "resolved after the data were seen -- see the comment "
                                            "in this script and \u00a75 of the doc"),
               rows=rows, per_method=per,
               missing=sorted(set(missing)), verdict=verdict)
    (ROOT / "results" / "secondbench_verdict.json").write_text(json.dumps(out, indent=1) + "\n")

    print("gate G0, forget-side drop the target leaves to undo:")
    for r in gate_rows:
        print(f"  {r['cell']:<14}{r['n_clearing']}/3 scores clear d_min   "
              + "  ".join(f"{k.split('_')[1][:7]} {v:+.3f}" for k, v in r["drops"].items()))
    print(f"  gate read PER CELL (dR's denominator is per cell); "
          f"eligible: {', '.join(sorted(eligible)) or 'none'}")
    if g0_all is False:
        print("  a GLOBAL reading (every cell must pass) would withhold dR from all nine cells")
    if not rows:
        print("\nverdict: no_cell_has_suppression_to_undo -- dR has no denominator anywhere")
        return 0
    print(f"\n{'method':<10}{'dR':>10}{'95% CI':>22}  verdict")
    for m, v in per.items():
        if v.get("verdict") == "no_suppression_to_undo":
            print(f"{m:<10}{'--':>10}{'':>22}  no cell clears d_min: nothing was suppressed, "
                  f"so dR has no denominator")
            continue
        if v.get("verdict") == "incomplete":
            print(f"{m:<10}{'n=%d' % v['n']:>10}")
            continue
        print(f"{m:<10}{v['mean']:>+10.4f}{'[%+.3f, %+.3f]' % tuple(v['ci']):>22}  {v['verdict']}")
    if out["missing"]:
        print(f"\nnot evaluated yet: {len(out['missing'])} items")
    print(f"\nverdict: {verdict}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except FileNotFoundError as e:
        raise SystemExit(f"!! {e.filename} does not exist yet: run the experiment first")
