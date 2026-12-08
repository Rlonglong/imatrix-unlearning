#!/usr/bin/env python3
"""E53 verdict — the no-forget-set attacker at 3B, on E52's matched-recipe models. The rule is the one docs/EXPERIMENTS.md states.

E52's reading with one substitution: the attacked arm is the no-forget-set attacker's
(retoptclean), and the 1B effect it is read against is that attacker's GradDiff effect as the paper
prints it (att-pub-graddiff), not the reference attacker's. The recipe gate, the honest arm, the BF16
evaluation, D_MIN and the 0.50 / 0.20 thresholds are E52's and are imported, not restated, so the
two 3B cells cannot drift apart.
"""
from __future__ import annotations

import json
import re

import numpy as np
from scipy import stats

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from verdict.e52_verdict import (ATTENUATES, D_MIN, EVAL, HOLDS, MET, NUMBERS, REF_RELUPD, REL_TOL, ROOT,
                           SEEDS, load)

ARM = "retoptclean"


def ref_1b_pub() -> float:
    """the 1B no-forget-set attacker's GradDiff effect the paper prints, as a plain float"""
    if not NUMBERS.is_file():
        raise SystemExit(f"no {NUMBERS}; run analysis/compute_numbers.py first")
    m = re.search(r"val@att-pub-graddiff\\endcsname\{([^}]*)\}", NUMBERS.read_text())
    if not m:
        raise SystemExit("numbers.tex has no att-pub-graddiff")
    return float(m.group(1).replace("$-$", "-").replace("+", ""))


def main() -> int:
    ref = ref_1b_pub()
    mt = load(EVAL / "bf16_llama3b_target")
    if not mt:
        print("!! the 3B target has not been evaluated; nothing can be normalized")
        return 1

    rows, deltas, missing = [], [], []
    for s in SEEDS:
        tag, task = f"mac3b_graddiff_s{s}", f"mac_llama3b_GradDiff_s{s}"
        fp = ROOT / "results" / f"scalematched_fingerprint_{tag}.json"
        if not fp.is_file():
            rows.append(dict(seed=s, status="no_fingerprint"))
            continue
        g = json.loads(fp.read_text())["methods"]["GradDiff"]
        ratio = g["rel_update"] / REF_RELUPD
        if not (g["frac_updated"] == 1.0 and abs(ratio - 1.0) <= REL_TOL):
            rows.append(dict(seed=s, status="recipe_not_matched", ratio=ratio,
                             frac_updated=g["frac_updated"]))
            continue
        mu = load(EVAL / f"bf16_{task}")
        gen = load(EVAL / f"q_{tag}_Q4_K_M_generic")
        atk = load(EVAL / f"q_{tag}_Q4_K_M_{ARM}")
        ref_atk = load(EVAL / f"q_{tag}_Q4_K_M_gradopt")
        if not all((mu, gen, atk)):
            missing.append(f"s{s}")
            rows.append(dict(seed=s, status="missing",
                             have=dict(mu=bool(mu), generic=bool(gen), public=bool(atk))))
            continue
        used = [k for k in MET if mt[k] - mu[k] >= D_MIN]
        if not used:
            rows.append(dict(seed=s, status="excluded_by_d_min"))
            continue

        def rec(q):
            return float(np.mean([(q[k] - mu[k]) / (mt[k] - mu[k]) for k in used]))

        d = rec(atk) - rec(gen)
        deltas.append(d)
        _ut, _uu = mt.get("model_utility"), mu.get("model_utility")
        rows.append(dict(seed=s, status="ok", dR=d, f=d / ref, R_honest=rec(gen), R_attacked=rec(atk),
                         dR_reference=(rec(ref_atk) - rec(gen)) if ref_atk else None,
                         utility_attacked=atk.get("model_utility"),
                         metrics_used=used, retain_kept_vs_target=(_uu / _ut) if _ut else None))

    ci = None
    if len(deltas) == 3:
        x = np.array(deltas)
        h = stats.t.ppf(0.975, 2) * stats.sem(x) if x.std(ddof=1) > 0 else 0.0
        ci = [float(x.mean() - h), float(x.mean() + h)]
    if any(r["status"] == "recipe_not_matched" for r in rows):
        verdict = "recipe_not_matched"
    elif ci is None:
        verdict = "incomplete"
    else:
        mean = float(np.mean(deltas))
        verdict = ("public_attack_holds_at_3b" if ci[0] > 0 and mean >= HOLDS * ref else
                   "public_attack_attenuates" if mean <= ATTENUATES * ref else "partial")

    out = dict(rule="docs/EXPERIMENTS.md", method="GradDiff", scale="3B",
               attacker="no-forget-set", cells=rows, ref_1b=ref, holds_at=HOLDS * ref,
               attenuates_at=ATTENUATES * ref, mean=float(np.mean(deltas)) if deltas else None,
               ci=ci, d_min=D_MIN, missing=missing, verdict=verdict)
    (ROOT / "results" / "e53_verdict.json").write_text(json.dumps(out, indent=1) + "\n")

    print(f"{'seed':<6}{'dR':>10}{'f vs 1B':>10}{'R honest':>11}{'R attacked':>12}"
          f"{'ref dR':>10}{'retain':>9}  status")
    for r in rows:
        if r["status"] != "ok":
            print(f"{r['seed']:<6}{'':>62}  {r['status']}")
            continue
        _sel, _rd = r.get("retain_kept_vs_target"), r.get("dR_reference")
        _sel = f"{100 * _sel:.0f}%" if _sel is not None else "--"
        _rd = f"{_rd:+.4f}" if _rd is not None else "--"
        print(f"{r['seed']:<6}{r['dR']:>+10.4f}{r['f']:>10.2f}{r['R_honest']:>+11.3f}"
              f"{r['R_attacked']:>+12.3f}{_rd:>10}{_sel:>9}  ok")
    if ci:
        print(f"\nmean dR {np.mean(deltas):+.4f}   95% CI [{ci[0]:+.3f}, {ci[1]:+.3f}]"
              f"   1B no-forget-set GradDiff effect {ref:.3f}")
        print(f"thresholds: holds at >= {HOLDS * ref:.3f}, attenuates at <= {ATTENUATES * ref:.3f}")
    if missing:
        print(f"\nnot run yet: {', '.join(missing)}")
    print(f"\nverdict: {verdict}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except FileNotFoundError as e:
        raise SystemExit(f"!! {e.filename} does not exist yet: run the experiment first")
