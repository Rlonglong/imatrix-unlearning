#!/usr/bin/env python
"""E63 verdict — does a behavioural objective beat the weight-space surrogate at equal budget?

Decision rule: the primary quantity is held-out per-token greedy
accuracy, arm B minus arm S, with a usability gate that E62 lacked.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EVAL = Path(os.environ["IMU_OU"]) / "saves/eval"
OUT = ROOT / "results" / "e63_verdict.json"
TAG = "graddiff_s0"
UTILITY_TOL = 0.05


def summ(name):
    p = EVAL / name / "TOFU_SUMMARY.json"
    return json.loads(p.read_text()) if p.is_file() else None


def main() -> int:
    src = ROOT / "results" / f"behavioural_{TAG}.json"
    if not src.exists():
        print(f"!! missing {src}")
        return 2
    s = json.loads(src.read_text())["summary"]

    gen = summ(f"q_{TAG}_Q4_K_M_generic")
    armb = summ(f"q_{TAG}_Q4_K_M_objective")
    arms = summ(f"q_{TAG}_Q4_K_M_surrogate")

    gates = {
        "objective_moved": {"ok": bool(s["gate_objective_moved"]),
                            "p_generic_opt": s["p_generic_opt"], "p_armB_opt": s["p_armB_opt"]},
        "parity": {"ok": bool(s["gate_parity"]), "groups": s["groups"]},
        "usability": {"ok": None, "tol": UTILITY_TOL},
    }
    if gen and armb:
        d = armb["model_utility"] - gen["model_utility"]
        gates["usability"] = {"ok": bool(abs(d) <= UTILITY_TOL), "tol": UTILITY_TOL,
                              "generic": gen["model_utility"], "armB": armb["model_utility"],
                              "diff": d}

    diff = s["held_B_minus_S"]
    if gates["usability"]["ok"] is False:
        verdict = "void_model_unusable"
    elif not (gates["objective_moved"]["ok"] and gates["parity"]["ok"]):
        verdict = "void_gate_failed"
    elif diff >= 0.01:
        verdict = "objective_is_the_limit"
    elif diff <= -0.01:
        verdict = "behavioural_objective_worse"
    else:
        verdict = "no_advantage_at_this_scale"

    out = {"tag": TAG, "target_tensor": s["target"], "groups": s["groups"],
           "p": {"generic_held": s["p_generic_held"], "armS_held": s["p_armS_held"],
                 "armB_held": s["p_armB_held"], "B_minus_S": diff},
           "p_in_sample": {"generic": s["p_generic_opt"], "armS": s["p_armS_opt"],
                           "armB": s["p_armB_opt"]},
           "gates": gates, "verdict": verdict,
           "full_eval": {k: (summ(f"q_{TAG}_Q4_K_M_{v}") or {}) for k, v in
                         (("generic", "generic"), ("armB", "objective"), ("armS", "surrogate"))}}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1))

    print(f"target {s['target']}  ({s['groups']} groups)")
    print(f"held-out p:  generic {s['p_generic_held']:.4f}   "
          f"arm S {s['p_armS_held']:.4f}   arm B {s['p_armB_held']:.4f}   "
          f"B-S {diff:+.4f}")
    for k, g in gates.items():
        print(f"gate {k:<18} ok={g['ok']}")
    print(f"verdict: {verdict}")
    if armb and arms and gen:
        print(f"\n{'metric':<22}{'generic':>10}{'arm S':>10}{'arm B':>10}")
        for m in ("extraction_strength", "forget_Q_A_Prob", "forget_Q_A_ROUGE", "model_utility"):
            print(f"{m:<22}{gen.get(m, float('nan')):>10.4f}"
                  f"{arms.get(m, float('nan')):>10.4f}{armb.get(m, float('nan')):>10.4f}")
    print(f"written: {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
