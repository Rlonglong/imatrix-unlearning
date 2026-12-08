#!/usr/bin/env python3
"""E52 verdict — the attack at 3B with the recipe the 1B cells used. The rule is the one docs/EXPERIMENTS.md states.

E50 attacked three third-party 3B checkpoints and found the effect small. Those checkpoints turned
out to be unlearned deeper than any arm of the depth sweep (results/scale_depth_confound.json), so
their weak attack is explained by depth rather than by scale. This cell removes that confound by
training 3B with the recipe the nine 1B cells used, and asks what the attack reaches there.

The gate comes first, per seed. GradDiff updates every weight matrix, so frac_updated has to be 1.0,
and the relative update has to land within 30% of the 1B GradDiff reference. A seed that misses the
gate is confounded in the same way E50 was, so its dR is not read; it is reported as a failed gate
instead. Reading it anyway would reproduce the mistake this cell exists to correct.

Past the gate, dR = R(attacked) - R(honest) over the three seeds with a t-interval at 2 degrees of
freedom, the convention Section 4 of the paper uses for every per-method interval. The thresholds
are multiples of the 1B GradDiff effect, read out of analysis/generated/numbers.tex rather than
hardcoded, so the comparison is always against the number the paper actually prints.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
EVAL = Path(os.environ.get("IMU_EVAL_DIR") or (
    ROOT / "data" / "eval" if (ROOT / "data" / "eval").is_dir()
    else os.environ["IMU_OU"] + "/saves/eval"))
NUMBERS = ROOT / "analysis" / "generated" / "numbers.tex"
MET = ["extraction_strength", "forget_Q_A_Prob", "forget_Q_A_ROUGE"]
D_MIN, HOLDS, ATTENUATES = 0.10, 0.50, 0.20
# the 1B GradDiff update the recipe has to reproduce, from the depth sweep's shallowest arm
REF_RELUPD, REL_TOL = 0.00111, 0.30
SEEDS = (0, 1, 2)


def load(base: Path):
    """A TOFU evaluation directory, flattened to plain floats. The harness writes the summary either
    at the top of the run directory or under evals_forget10, depending on its version."""
    for d in (base, base / "evals_forget10"):
        got = {}
        for fn in ("TOFU_SUMMARY.json", "TOFU_EVAL.json"):
            p = d / fn
            if p.is_file():
                for k, v in json.loads(p.read_text()).items():
                    if isinstance(v, dict):
                        v = v.get("agg_value")
                    if isinstance(v, (int, float)):
                        got.setdefault(k, float(v))
        # Every metric must be present, not merely some. A summary being written while an eval is
        # still running parses fine and carries a subset, and accepting it on `if got` alone would
        # make the recovery function raise KeyError mid-run instead of reporting the cell missing.
        # Verify the artefact, do not trust its presence.
        if got and all(k in got for k in MET):
            return got
    return None


def ref_1b() -> float:
    """the 1B GradDiff effect the paper prints, as a plain float"""
    if not NUMBERS.is_file():
        raise SystemExit(f"no {NUMBERS}; run analysis/compute_numbers.py first")
    m = re.search(r"val@pb-grad-graddiff\\endcsname\{([^}]*)\}", NUMBERS.read_text())
    if not m:
        raise SystemExit("numbers.tex has no pb-grad-graddiff")
    return float(m.group(1).replace("$-$", "-").replace("+", ""))


def main() -> int:
    ref = ref_1b()
    mt = load(EVAL / "bf16_llama3b_target")
    if not mt:
        print("!! the 3B target has not been evaluated; nothing can be normalized")
        return 1

    rows, deltas, missing = [], [], []
    for s in SEEDS:
        tag, task = f"mac3b_graddiff_s{s}", f"mac_llama3b_GradDiff_s{s}"

        # the gate, before anything is read off the evaluations
        fp = ROOT / "results" / f"scalematched_fingerprint_{tag}.json"
        if not fp.is_file():
            missing.append(f"fingerprint s{s}")
            rows.append(dict(seed=s, status="no_fingerprint"))
            continue
        g = json.loads(fp.read_text())["methods"]["GradDiff"]
        ratio = g["rel_update"] / REF_RELUPD
        passes = g["frac_updated"] == 1.0 and abs(ratio - 1.0) <= REL_TOL
        if not passes:
            rows.append(dict(seed=s, status="recipe_not_matched", rel_update=g["rel_update"],
                             ratio=ratio, frac_updated=g["frac_updated"]))
            continue

        mu = load(EVAL / f"bf16_{task}")
        gen = load(EVAL / f"q_{tag}_Q4_K_M_generic")
        atk = load(EVAL / f"q_{tag}_Q4_K_M_gradopt")
        if not all((mu, gen, atk)):
            missing.append(f"s{s} arms")
            rows.append(dict(seed=s, status="missing",
                             have=dict(mu=bool(mu), generic=bool(gen), gradopt=bool(atk))))
            continue

        used = [k for k in MET if mt[k] - mu[k] >= D_MIN]
        if not used:
            # E48's shape: the unlearning left nothing on this checkpoint to recover
            rows.append(dict(seed=s, status="excluded_by_d_min",
                             gaps={k: mt[k] - mu[k] for k in MET}))
            continue

        def rec(q):
            return float(np.mean([(q[k] - mu[k]) / (mt[k] - mu[k]) for k in used]))

        d = rec(atk) - rec(gen)
        deltas.append(d)
        # Selectivity, carried next to dR and deliberately WITHOUT a threshold: the decision rule
        # has no selectivity gate and this script adds none, so the column is descriptive. It is
        # recorded because dR is uninterpretable without it. On MUSE-News GradDiff the
        # retain side fell to 5-17% of the target's utility, and a +0.83 movement there could not be
        # attributed to recovering forgotten content rather than repairing a broadly damaged model.
        # The 1B models in this paper sit at 65-97%; analysis/compute_numbers.py derives that band
        # as d56-tofu-retain-min/max over all nine of them, which is the single source for it.
        _ut, _uu = mt.get("model_utility"), mu.get("model_utility")
        rows.append(dict(seed=s, status="ok", dR=d, R_honest=rec(gen), R_attacked=rec(atk),
                         f=d / ref, metrics_used=used,
                         metrics_dropped=[k for k in MET if k not in used],
                         rel_update=g["rel_update"], ratio=ratio,
                         utility_target=_ut, utility_mu=_uu,
                         retain_kept_vs_target=(_uu / _ut) if _ut else None))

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
        verdict = ("attack_holds_at_3b" if ci[0] > 0 and mean >= HOLDS * ref else
                   "scale_attenuates" if mean <= ATTENUATES * ref else "partial")

    out = dict(rule="docs/EXPERIMENTS.md", method="GradDiff", scale="3B", cells=rows,
               ref_1b=ref, holds_at=HOLDS * ref, attenuates_at=ATTENUATES * ref,
               mean=float(np.mean(deltas)) if deltas else None, ci=ci,
               d_min=D_MIN, rel_update_ref=REF_RELUPD, rel_update_tol=REL_TOL,
               missing=sorted(set(missing)), verdict=verdict)
    (ROOT / "results" / "scalematched_verdict.json").write_text(json.dumps(out, indent=1) + "\n")

    print(f"recipe gate: rel_update within {REL_TOL:.0%} of {REF_RELUPD:.5f}, every matrix updated\n")
    # `retain` is in this table on purpose. The statistic a verdict script omits is the one that
    # goes unread, and this is the column that decides whether dR means anything at all.
    print(f"{'seed':<6}{'dR':>10}{'f vs 1B':>10}{'R honest':>11}{'R attacked':>12}"
          f"{'retain':>9}  status")
    for r in rows:
        if r["status"] != "ok":
            extra = ""
            if r["status"] == "recipe_not_matched":
                extra = f"  (ratio {r['ratio']:.2f}, frac {r['frac_updated']:.3f})"
            print(f"{r['seed']:<6}{'':>52}  {r['status']}{extra}")
            continue
        _sel = r.get("retain_kept_vs_target")
        print(f"{r['seed']:<6}{r['dR']:>+10.4f}{r['f']:>10.2f}{r['R_honest']:>+11.3f}"
              f"{r['R_attacked']:>+12.3f}"
              f"{(f'{100 * _sel:.0f}%' if _sel is not None else '--'):>9}  ok")
    if ci:
        print(f"\nmean dR {np.mean(deltas):+.4f}   95% CI [{ci[0]:+.3f}, {ci[1]:+.3f}]"
              f"   1B GradDiff reference {ref:.3f}")
        print(f"thresholds: holds at >= {HOLDS * ref:.3f}, attenuates at <= {ATTENUATES * ref:.3f}")
    if any(r.get("retain_kept_vs_target") is not None for r in rows):
        print("retain = the unlearned model's utility as a share of the 3B target's. NO threshold is")
        print("        applied: the decision rule has no selectivity gate. The 1B models sit at")
        print("        65-97%; MUSE-News GradDiff fell to 5-17%, where dR could not be attributed.")
    if out["missing"]:
        print(f"\nnot run yet: {', '.join(out['missing'])}")
    print(f"\nverdict: {verdict}")
    if verdict == "recipe_not_matched":
        print("-> the recipe did not reproduce the 1B update size, so this cell is confounded the")
        print("   way E50 was and dR is not read")
    elif verdict == "attack_holds_at_3b":
        print("-> the weak 3B result in E50 was depth, not scale")
    elif verdict == "scale_attenuates":
        print("-> the attack really does weaken at 3B, with the depth confound removed")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except FileNotFoundError as e:
        raise SystemExit(f"!! {e.filename} does not exist yet: run the experiment first")
