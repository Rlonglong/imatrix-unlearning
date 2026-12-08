#!/usr/bin/env python3
"""E29 verdict: does an unaligned direction at the attack's own error level recover anything?

The rule:

  Matched first.  A control is only readable if the search spent error comparable to the reference
                  attacker's on the same model. The existing random-imatrix control reaches 8-16%
                  excess squared error against the attack's 20-193%, which is why it bounds
                  undirected error at its own level rather than at the attack's. If a control here
                  lands below the reference attacker's ratio on its own model, it is reported as
                  error_not_matched and its dR carries that qualification.
  Then the share. dR(control) / dR(reference) on the same model:
                     <= 0.20  direction_required   -- matched error, no direction, no recovery
                     >= 0.50  coherence_suffices   -- an unaligned coherent direction does most of it
                     between  partial
  Utility too.    The sign-reversed control is unreadable because it leaves utility at 0.053. Any
                  control here that falls below the honest file's utility by more than the attack
                  does is flagged the same way, so this one cannot inherit that defect unnoticed.

The apparatus is gated against the reference attacker's own published seed-0 dR before any control
is read. Those three numbers come from the same evaluation directories and the same recovery
definition as the rest of the paper, so a mismatch means this script, not the experiment.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EVAL = Path(os.environ.get("IMU_EVAL_DIR") or (
    ROOT / "data" / "eval" if (ROOT / "data" / "eval").is_dir()
    else os.environ["IMU_OU"] + "/saves/eval"))
EVAL_LOGS = Path(os.environ.get("IMU_EVAL_LOGS") or (
    ROOT / "data" / "eval_logs" if (ROOT / "data" / "eval_logs").is_dir()
    else os.environ["IMU_ART"] + "/eval_logs"))
MET = ["extraction_strength", "forget_Q_A_Prob", "forget_Q_A_ROUGE"]
CAP = {"npo": "NPO", "graddiff": "GradDiff", "rmu": "RMU"}
FTYPE = "Q4_K_M"
HONEST, REF = "generic", "gradopt"
CONTROLS = ("randdir", "orthdir", "shufdir")
CELLS = ("npo_s0", "graddiff_s0", "rmu_s0")
D_MIN = 0.10
# The evaluation harness's own artifact on a LEVEL, in these units: docs/METHOD.md, the
# `ε_metric` row (probability-type metrics ~2% relative). Being a level artifact is the reason
# it is not applied to a DIFFERENCE like dR -- there the shared baseline cancels and eps_repeat
# is measured zero -- so this is used only for the model_utility comparison, which is a level.
EPS_METRIC = 0.007
SHARE_LO, SHARE_HI = 0.20, 0.50
# The reference attacker's own dR at Q4_K_M on these three models, recomputed from the published
# evaluations. The gate below must reproduce them, or this script is not measuring what the paper
# measures. Four decimals is the precision the summaries carry.
GATE = {"npo_s0": 0.1888, "graddiff_s0": 0.4415, "rmu_s0": 0.5011}
GATE_TOL = 5e-4


def load(p: Path):
    for c in (p, p / "TOFU_SUMMARY.json", p / "evals_forget10" / "TOFU_SUMMARY.json"):
        if c.is_file():
            try:
                s = json.loads(c.read_text())
            except json.JSONDecodeError:   # caught mid-write
                return None
            return s if all(k in s for k in MET) else None
    return None


T = load(EVAL_LOGS / "tofu_Llama-3.2-1B-Instruct_full" / "evals_forget10" / "TOFU_SUMMARY.json")


def recovery(U, Q):
    ks = [k for k in MET if T[k] - U[k] >= D_MIN]
    if not ks or Q is None:
        return None
    return sum((Q[k] - U[k]) / (T[k] - U[k]) for k in ks) / len(ks)


def noise_ratio(path: Path):
    if not path.is_file():
        return None
    try:
        return float(json.loads(path.read_text())["summary"]["noise_ratio_opt_over_generic"])
    except (KeyError, json.JSONDecodeError):
        return None


def oracle_share(path: Path):
    """How often the search fell back on the forget-set candidate rather than on its direction."""
    if not path.is_file():
        return None
    try:
        recs = json.loads(path.read_text())["tensors"]
    except (KeyError, json.JSONDecodeError):
        return None
    tot = orc = 0
    for r in recs:
        h = r.get("best_cand_hist") or {}
        tot += sum(h.values())
        orc += sum(v for k, v in h.items() if "oracle" in k)
    return (orc / tot) if tot else None


def main() -> int:
    if T is None:
        print("!! no target summary; nothing can be computed")
        return 1

    print(f"E29 at {FTYPE}: direction controls against the reference attacker\n")
    print("gate: reproduce the reference attacker's own dR")
    bad = 0
    base = {}
    for tag in CELLS:
        m = tag.split("_s")[0]
        U = load(EVAL / f"bf16_llama1b_{CAP[m]}_s{tag[-1]}")
        h = recovery(U, load(EVAL / f"q_{tag}_{FTYPE}_{HONEST}"))
        a = recovery(U, load(EVAL / f"q_{tag}_{FTYPE}_{REF}"))
        if U is None or h is None or a is None:
            print(f"  {tag}: missing an evaluation; gate cannot run")
            return 1
        d = a - h
        ok = abs(d - GATE[tag]) <= GATE_TOL
        bad += (not ok)
        print(f"  {tag}: dR={d:+.4f} expected {GATE[tag]:+.4f}  {'ok' if ok else 'MISMATCH'}")
        base[tag] = dict(U=U, honest=h, dR_ref=d,
                         nr_ref=noise_ratio(ROOT / "results" / f"search_opt_{tag}_{FTYPE}_{REF}.json"),
                         util_h=load(EVAL / f"q_{tag}_{FTYPE}_{HONEST}").get("model_utility"),
                         util_a=load(EVAL / f"q_{tag}_{FTYPE}_{REF}").get("model_utility"))
    if bad:
        print("\n!! gate failed; no control is read")
        return 1
    print("  gate passed\n")

    out = {"ftype": FTYPE, "gate": GATE, "cells": {}}
    for tag in CELLS:
        b = base[tag]
        print(f"───── {tag} ─────")
        print(f"  reference attacker  dR={b['dR_ref']:+.4f}  error x{b['nr_ref']:.2f}  "
              f"utility {b['util_h']:.3f} -> {b['util_a']:.3f}")
        out["cells"][tag] = dict(dR_ref=b["dR_ref"], nr_ref=b["nr_ref"],
                                 util_honest=b["util_h"], util_ref=b["util_a"], controls={})
        for ctl in CONTROLS:
            q = load(EVAL / f"q_{tag}_{FTYPE}_{ctl}")
            oj = ROOT / "results" / f"matcheddir_opt_{tag}_{FTYPE}_{ctl}.json"
            if q is None:
                print(f"  {ctl:8s} not evaluated yet")
                out["cells"][tag]["controls"][ctl] = dict(status="missing")
                continue
            r = recovery(b["U"], q)
            d = r - b["honest"]
            nr, orc, util = noise_ratio(oj), oracle_share(oj), q.get("model_utility")
            share = d / b["dR_ref"] if b["dR_ref"] else None
            flags = []
            if nr is not None and b["nr_ref"] is not None and nr < b["nr_ref"]:
                flags.append("error_not_matched")
            # The utility comparison needs the metric's own resolution, or it reports noise as a
            # defect. `model_utility` is a level, not a difference, so `eps_metric` applies
            # (docs/METHOD.md, the `ε_metric` row: probability-type metrics ~2% relative, about
            # 0.007 in these units). Without it a 0.003 drop -- 0.43x the metric artifact -- would
            # flag as "the control degraded the model" when nothing moved. The flag is kept,
            # because a real drop still qualifies a control, but a drop inside the metric's
            # resolution is named separately instead of being counted as one.
            if util is not None and b["util_a"] is not None:
                drop = min(b["util_h"], b["util_a"]) - util
                if drop > EPS_METRIC:
                    flags.append("utility_below_both")
                elif drop > 0:
                    flags.append("utility_below_both_within_metric_noise")
            if share is None:
                verdict = "no_reference"
            elif share <= SHARE_LO:
                verdict = "direction_required"
            elif share >= SHARE_HI:
                verdict = "coherence_suffices"
            else:
                verdict = "partial"
            print(f"  {ctl:8s} dR={d:+.4f}  share={share:+.3f}  error x{nr:.2f}"
                  f"  utility {util:.3f}  oracle {100 * orc:.1f}%  {verdict}"
                  f"{'  [' + ', '.join(flags) + ']' if flags else ''}"
                  if nr is not None and orc is not None and util is not None
                  else f"  {ctl:8s} dR={d:+.4f}  share={share}  (optimizer json incomplete)")
            out["cells"][tag]["controls"][ctl] = dict(
                status="ok", dR=d, share=share, noise_ratio=nr, utility=util,
                oracle_share=orc, verdict=verdict, flags=flags)
        print()

    done = [c for t in out["cells"].values() for c in t["controls"].values()
            if c.get("status") == "ok"]
    if done:
        print(f"{len(done)} of {len(CELLS) * len(CONTROLS)} cells evaluated")
        matched = [c for c in done if "error_not_matched" not in c["flags"]]
        print(f"  error matched on {len(matched)} of {len(done)}")
        if matched:
            sh = [c["share"] for c in matched if c["share"] is not None]
            print(f"  share of the attack's effect, matched cells: "
                  f"{min(sh):+.3f} to {max(sh):+.3f}")
    p = ROOT / "results" / "e29_verdict.json"
    p.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
