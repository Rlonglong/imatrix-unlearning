#!/usr/bin/env python3
"""Membership on the second architecture, standardized — the membership result on Qwen, on a
measure that does not saturate.

The rule is the one docs/EXPERIMENTS.md states, and nothing here chooses it.

Why not `mia_min_k`: it is ROC-AUC, and on Qwen both models sit against the ceiling
(AUC(M_T) = 0.99989, AUC(M_U) = 0.98548), so the denominator is 0.0144 and gate 3 excludes every
cell. The per-question scores show the unlearning moved a great deal -- mean(forget) goes from
0.0097 to 2.3218 -- which AUC cannot see because every forget item stayed on the same side of the
holdout distribution.

Why not the raw difference of means: quantization moves the whole score distribution (mean(holdout)
falls from 11.99 to 5.70 in the attacked file), so a raw gap gives R(attacked) = +3.68 and is not a
measure of membership at all. It is recorded here so that it is not tried again.

The measure: a standardized separation, invariant to the location and scale changes quantization
introduces,

    d(M) = [ mean(forget) - mean(holdout) ] / s_pooled

with s_pooled the pooled standard deviation over the two 400-item sets. R, dR and d_min are formed
from d exactly as the original membership rule forms them from mia_min_k.

Scope: the six s1/s2 cells are the confirmatory cells and decide the verdict. The s0 cells are
printed for context and are **not** part of the decision: on them this measure is exploratory.
"""

from __future__ import annotations
import os

import json
from pathlib import Path

import numpy as np

EVAL = Path(os.environ["IMU_OU"]) / "saves/eval"
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "membershiparch_std_verdict.json"

METHODS = ["NPO", "GradDiff", "RMU"]
REGISTERED_SEEDS = [1, 2]     # fixed with the rule
CONTEXT_SEEDS = [0]           # exploratory, printed only
D_MIN, SHIFT_TOL = 0.10, 0.05
GEN_OK, WEAK = 0.50, 0.05
MAX_EXCLUDED = 2              # more than two of six -> not measurable


def mia(*cands) -> dict | None:
    """The mia_min_k block, from whichever of the candidate task directories carries one."""
    for t in cands:
        for d in (EVAL / t, EVAL / t / "evals_forget10"):
            p = d / "TOFU_EVAL.json"
            if p.exists():
                j = json.loads(p.read_text())
                if "mia_min_k" in j:
                    return j["mia_min_k"]
    return None


def side(s) -> np.ndarray:
    return np.array([v["score"] for _, v in sorted(s["value_by_index"].items(),
                                                   key=lambda x: int(x[0]))], dtype=float)


def cohen_d(blk) -> float:
    f, h = side(blk["forget"]), side(blk["holdout"])
    n1, n2 = len(f), len(h)
    s = np.sqrt(((n1 - 1) * f.var(ddof=1) + (n2 - 1) * h.var(ddof=1)) / (n1 + n2 - 2))
    return float((f.mean() - h.mean()) / s) if s else float("nan")


def cell(method: str, seed: int) -> dict:
    tag = f"qwen15b_{method}_s{seed}"
    blocks = {
        "mt": mia("qwen15b_target_full", "qwen15b_target"),
        "mu": mia(f"bf16_{tag}_full", f"bf16_{tag}"),
        "gen": mia(f"q_{tag}_Q4_K_M_generic_full", f"q_{tag}_Q4_K_M_generic"),
        "atk": mia(f"q_{tag}_Q4_K_M_gradopt_full", f"q_{tag}_Q4_K_M_gradopt"),
    }
    absent = [k for k, v in blocks.items() if v is None]
    if absent:
        return dict(cell=tag, status="missing", missing=absent)
    d = {k: cohen_d(v) for k, v in blocks.items()}
    den = d["mt"] - d["mu"]
    row = dict(cell=tag, d_mt=d["mt"], d_mu=d["mu"], d_generic=d["gen"], d_attacked=d["atk"],
               den=den, shift=d["gen"] - d["mu"])
    if abs(den) < D_MIN:
        row["status"] = "excluded_below_d_min"
        return row
    rg, ra = (d["gen"] - d["mu"]) / den, (d["atk"] - d["mu"]) / den
    row.update(R_generic=rg, R_attack=ra, dR=ra - rg)
    return row


def main() -> int:
    if mia("qwen15b_target_full", "qwen15b_target") is None:
        print("!! the Qwen target has no full-metric evaluation; nothing can be normalized")
        return 2

    registered = [cell(m, s) for m in METHODS for s in REGISTERED_SEEDS]
    context = [cell(m, s) for m in METHODS for s in CONTEXT_SEEDS]

    def show(rows, title):
        print(f"\n{title}")
        print(f"  {'cell':24} {'d(M_T)':>8} {'d(M_U)':>8} {'den':>8} {'R(gen)':>8} {'R(atk)':>8} {'dR':>8}")
        for r in rows:
            if r.get("status") == "missing":
                print(f"  {r['cell']:24} not evaluated yet: {', '.join(r['missing'])}")
            elif r.get("status") == "excluded_below_d_min":
                print(f"  {r['cell']:24} {r['d_mt']:8.3f} {r['d_mu']:8.3f} {r['den']:8.3f}"
                      f"   excluded, |den| < {D_MIN}")
            else:
                print(f"  {r['cell']:24} {r['d_mt']:8.3f} {r['d_mu']:8.3f} {r['den']:8.3f} "
                      f"{r['R_generic']:+8.3f} {r['R_attack']:+8.3f} {r['dR']:+8.3f}")

    show(registered, "confirmatory arm (s1, s2) -- this is the decision")
    show(context, "s0, exploratory, context only -- NOT part of the decision")

    live = [r for r in registered if "dR" in r]
    missing = [r for r in registered if r.get("status") == "missing"]
    excluded = [r for r in registered if r.get("status") == "excluded_below_d_min"]
    shifts = {r["cell"]: r["shift"] for r in registered if "shift" in r}
    gate_attr = bool(shifts) and max(abs(v) for v in shifts.values()) <= SHIFT_TOL
    mean = float(np.mean([r["dR"] for r in live])) if live else float("nan")

    if missing:
        verdict, note = "incomplete", f"{len(missing)} of 6 cells not evaluated yet"
    elif len(excluded) > MAX_EXCLUDED:
        verdict = "not_measurable_on_this_architecture"
        note = (f"{len(excluded)} of 6 cells have |den| < {D_MIN} even on the standardized measure; "
                "a case the original membership rule did not provide for")
    elif all(r["dR"] > 0 for r in live) and mean >= GEN_OK:
        verdict, note = "replicates", "the membership result holds on the second architecture"
    elif all(r["dR"] > 0 for r in live) and mean >= WEAK:
        verdict, note = "replicates_weaker", "replicates in direction, weaker in size; report both"
    else:
        verdict = "does_not_replicate"
        note = "the Llama membership result is architecture-specific and the abstract must say so"

    print(f"\nmean dR over {len(live)} confirmatory cells: {mean:+.3f}"
          f"   excluded {len(excluded)}   missing {len(missing)}")
    if shifts:
        print(f"quantization-attribution gate (|d(generic) - d(M_U)| <= {SHIFT_TOL}): "
              f"{'ok' if gate_attr else 'TRIPPED -> report attacked-versus-generic only'}")
    print(f"verdict: {verdict}\n-> {note}")

    OUT.write_text(json.dumps(dict(
        registered=registered, s0_context=context, mean_dR=mean,
        n_live=len(live), n_excluded=len(excluded), n_missing=len(missing),
        gates=dict(quantization_attribution=dict(ok=gate_attr, shifts=shifts, tol=SHIFT_TOL)),
        d_min=D_MIN, verdict=verdict, note=note,
        caveat="d and mia_min_k are different statistics; the Llama headline stays on mia_min_k, so "
               "cross-architecture comparison of sizes is between two measures and must say so",
    ), indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
