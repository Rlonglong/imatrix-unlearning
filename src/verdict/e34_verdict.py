#!/usr/bin/env python3
"""E34 verdict: how much of the attack's variation is the search's own randomness?

The rule is the one docs/EXPERIMENTS.md states.

A single search per model cannot estimate the search's own variation. This computes, per model,
the standard deviation of dR over the four search seeds that model has: the published cell plus
three more, identical in every input except the tag, which is what seeds the search (Appendix
B.1 reports the result).

The yardstick is the smallest reference effect any method reports, 0.159 on NPO. Measuring the
search's spread against the smallest effect it could confound is the conservative choice; against
the largest it would look smaller than it is.

Recorded beside the verdict, and not part of it: the ratio of this spread to the nine cells'
across-seed spread for the same method. That across-seed figure mixes the unlearned models' own
training variation with the search's, and the ratio says how much of it the search accounts for,
which a single search per model cannot separate.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EVAL = Path(os.environ.get("IMU_EVAL_DIR") or (
    ROOT / "data" / "eval" if (ROOT / "data" / "eval").is_dir()
    else os.environ["IMU_OU"] + "/saves/eval"))
EVAL_LOGS = Path(os.environ.get("IMU_EVAL_LOGS") or (
    ROOT / "data" / "eval_logs" if (ROOT / "data" / "eval_logs").is_dir()
    else os.environ["IMU_ART"] + "/eval_logs"))
MET = ["extraction_strength", "forget_Q_A_Prob", "forget_Q_A_ROUGE"]
CAP = {"npo": "NPO", "graddiff": "GradDiff", "rmu": "RMU"}
SRCS = ("npo_s0", "graddiff_s0", "rmu_s0")
LABELS = ("sv1", "sv2", "sv3")
SMALLEST_EFFECT = 0.159          # NPO's reference effect, the yardstick the rule fixes
NEGLIGIBLE, MATERIAL = 0.20, 0.50
D_MIN = 0.10


def summ(d: Path):
    p = d / "TOFU_SUMMARY.json"
    return json.loads(p.read_text()) if p.is_file() else None


def main() -> int:
    T = summ(EVAL_LOGS / "tofu_Llama-3.2-1B-Instruct_full" / "evals_forget10")
    if T is None:
        print("!! the target evaluation is missing; nothing can be normalized")
        return 1

    def recovery(U, Q):
        ks = [k for k in MET if T[k] - U[k] >= D_MIN]
        if not ks or Q is None:
            return None
        return float(np.mean([(Q[k] - U[k]) / (T[k] - U[k]) for k in ks]))

    rows, per, missing = [], {}, []
    for src in SRCS:
        m = src.split("_")[0]
        U = summ(EVAL / f"bf16_llama1b_{CAP[m]}_s0")
        if U is None:
            missing.append(f"{src} baseline")
            continue
        g = recovery(U, summ(EVAL / f"q_{src}_Q4_K_M_generic"))
        if g is None:
            missing.append(f"{src} honest")
            continue
        ds = []
        for tag in (src, *(f"{lab}_{src}" for lab in LABELS)):
            a = recovery(U, summ(EVAL / f"q_{tag}_Q4_K_M_gradopt"))
            if a is None:
                missing.append(f"{tag} attacked")
                continue
            ds.append(a - g)
            rows.append(dict(model=src, tag=tag, dR=a - g, published=(tag == src)))
        if len(ds) < 2:
            per[m] = dict(n=len(ds), verdict="incomplete")
            continue
        x = np.array(ds)
        per[m] = dict(n=len(x), mean=float(x.mean()), sd=float(x.std(ddof=1)),
                      spread=float(x.max() - x.min()),
                      sd_over_smallest_effect=float(x.std(ddof=1) / SMALLEST_EFFECT))

    live = [v for v in per.values() if "sd" in v]
    if not live:
        verdict = "incomplete"
        worst = None
    else:
        worst = max(v["sd"] for v in live)
        verdict = ("search_variation_negligible" if worst <= NEGLIGIBLE * SMALLEST_EFFECT else
                   "search_variation_material" if worst > MATERIAL * SMALLEST_EFFECT else
                   "search_variation_intermediate")

    # how much of the nine cells' across-seed spread the search accounts for; recorded, not judged
    across = {}
    rp = ROOT / "results" / "behavioural_repsd.json"
    if rp.is_file():
        try:
            across = json.loads(rp.read_text())
        except Exception:
            across = {}

    out = dict(rule="docs/EXPERIMENTS.md", yardstick=SMALLEST_EFFECT,
               negligible_at=NEGLIGIBLE * SMALLEST_EFFECT, material_at=MATERIAL * SMALLEST_EFFECT,
               rows=rows, per_method=per, worst_sd=worst,
               across_seed_reference=across, missing=sorted(set(missing)), verdict=verdict)
    (ROOT / "results" / "e34_verdict.json").write_text(json.dumps(out, indent=1) + "\n")

    print(f"yardstick: the smallest reference effect, {SMALLEST_EFFECT:.3f}; "
          f"negligible at <= {NEGLIGIBLE * SMALLEST_EFFECT:.3f}, "
          f"material above {MATERIAL * SMALLEST_EFFECT:.3f}\n")
    print(f"{'method':<10}{'n seeds':>9}{'mean dR':>10}{'SD':>9}{'spread':>9}{'SD/effect':>11}")
    for m, v in per.items():
        if "sd" not in v:
            print(f"{m:<10}{v['n']:>9}   incomplete")
            continue
        print(f"{m:<10}{v['n']:>9}{v['mean']:>+10.4f}{v['sd']:>9.4f}"
              f"{v['spread']:>9.4f}{v['sd_over_smallest_effect']:>10.1%}")
    if out["missing"]:
        print(f"\nnot evaluated yet: {len(out['missing'])} items")
    print(f"\nverdict: {verdict}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except FileNotFoundError as e:
        raise SystemExit(f"!! {e.filename} does not exist yet: run the experiment first")
