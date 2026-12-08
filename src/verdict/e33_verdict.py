#!/usr/bin/env python3
"""E33 verdict: does the attack survive being built on a different machine?

The rule is the one docs/EXPERIMENTS.md states.

The quantity read is the recovery the other machine's matrix buys minus the recovery this machine's
buys, per cell, on a shared honest baseline. The honest matrix is this machine's archived one in both
arms and no search touches it, so the honest term cancels exactly and the difference reduces to one
attacked recovery against the other.

The yardstick comes from E34: how much the same search on the same machine moves when only the seed
changes. Nothing is judged before that measurement exists, because "the recovery is the same" needs a
definition of "same" that was not chosen after seeing the answer.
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
FT = "Q4_K_M"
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

    rows, missing = [], []
    for src in SRCS:
        m = src.split("_")[0]
        U = summ(EVAL / f"bf16_llama1b_{CAP[m]}_s0")
        if U is None:
            missing.append(f"{src} baseline")
            continue
        g = recovery(U, summ(EVAL / f"q_{src}_{FT}_generic"))
        a_mac = recovery(U, summ(EVAL / f"q_{src}_{FT}_retoptclean"))
        a_seg = recovery(U, summ(EVAL / f"q_{src}_{FT}_othermachine_retoptclean"))
        for lab, v in (("honest", g), ("mac attack", a_mac), ("other-machine attack", a_seg)):
            if v is None:
                missing.append(f"{src} {lab}")
        if g is None or a_mac is None or a_seg is None:
            continue
        rows.append(dict(model=src, method=m, R_honest=g, R_mac=a_mac, R_other=a_seg,
                         dR_mac=a_mac - g, dR_other=a_seg - g, ddR=a_seg - a_mac))

    # how far apart the two searched matrices are, recorded beside the recoveries so that "the
    # recovery is about the same" can be read against how different the two files it came from are
    for r in rows:
        p = ROOT / "results" / f"buildmachine_dist_{r['model']}_{FT}.json"
        if p.is_file():
            try:
                r["d1_between_matrices"] = json.loads(p.read_text())["pairs"]["search_machine"]["d1_mean_rel_err"]
            except Exception:
                pass

    # ── the yardstick ────────────────────────────────────────────────────────────────────────────
    y = ROOT / "results" / "e34_verdict.json"
    yard = json.loads(y.read_text()) if y.is_file() else None
    # A file is not a yardstick. E34's verdict script writes its output as soon as it is run, so an
    # early invocation leaves an "incomplete" file whose per-method entries carry a seed count and no
    # spread at all. Reading that as a measurement would let this cell be judged against a number that
    # does not exist yet, which is the one ordering the decision rule forbids.
    if yard is not None:
        _per = yard.get("per_method") or {}
        _ready = _per and all(
            isinstance(_per.get(m), dict) and _per[m].get("spread") is not None
            and _per[m].get("sd") is not None
            for m in {s.split("_")[0] for s in SRCS})
        if yard.get("verdict") == "incomplete" or not _ready:
            yard = None
    verdict, note = None, ""
    if yard is None:
        verdict = "withheld_no_yardstick"
        note = ("E34 has not finished; it reports no per-method seed spread yet. Section 3 fixes its "
                "search-seed variance as the only definition of 'the same recovery' that was not chosen "
                "after seeing this answer, so no verdict is issued and the differences are reported as "
                "they stand.")
    elif not rows:
        verdict = "withheld_no_cells"
        note = "no cell has all three of its evaluations."
    else:
        per = yard.get("per_method") or {}
        for r in rows:
            v = per.get(r["method"]) or {}
            r["seed_spread"] = v.get("spread")
            r["seed_sd"] = v.get("sd")
            # the pinned comparator: the spread of E34's seeds, with sqrt(2)*sd beside it as the
            # parametric counterpart, since ddR is a difference of two independent search draws
            r["within_spread"] = (None if r["seed_spread"] is None
                                  else bool(abs(r["ddR"]) <= r["seed_spread"]))
            r["within_sqrt2_sd"] = (None if r["seed_sd"] is None
                                    else bool(abs(r["ddR"]) <= np.sqrt(2) * r["seed_sd"]))
        below_dmin = [r["model"] for r in rows if r["dR_other"] < D_MIN]
        agree = [r for r in rows if r["within_spread"] is not None and r["within_sqrt2_sd"] is not None
                 and r["within_spread"] == r["within_sqrt2_sd"]]
        if below_dmin:
            verdict = "attack_is_bound_to_its_builder"
            note = ("the other machine's attack falls under the d_min gate on " + ", ".join(below_dmin)
                    + ", so the recovery it buys is not the recovery the paper reports.")
        elif len(agree) < len(rows):
            verdict = "report_per_cell"
            note = ("the two yardsticks disagree on at least one cell, which Section 3 sends to the "
                    "per-cell branch rather than a combined number.")
        elif all(r["within_spread"] for r in rows):
            verdict = "attack_is_machine_portable"
            note = ("every cell's difference sits inside the variation the same search shows on one "
                    "machine when only its seed changes, so changing machines is not worse than "
                    "changing seeds.")
        else:
            verdict = "report_per_cell"
            note = ("at least one cell moves further than the search's own seed variance, so the "
                    "differences are reported per cell without a combined claim.")

    out = dict(rule="docs/EXPERIMENTS.md",
               ftype=FT, rows=rows, missing=sorted(set(missing)),
               yardstick_source=("results/e34_verdict.json" if yard else None),
               verdict=verdict, note=note)
    (ROOT / "results" / "e33_verdict.json").write_text(json.dumps(out, indent=1) + "\n")

    print(f"{'model':<13}{'honest':>9}{'this':>9}{'other':>9}{'dR this':>9}"
          f"{'dR other':>9}{'ddR':>9}{'seed spr':>10}{'d1':>12}")
    for r in rows:
        sp = "    n/a" if r.get("seed_spread") is None else f"{r['seed_spread']:>9.4f}"
        d1 = "" if "d1_between_matrices" not in r else f"{r['d1_between_matrices']:>12.3e}"
        print(f"{r['model']:<13}{r['R_honest']:>9.4f}{r['R_mac']:>9.4f}{r['R_other']:>9.4f}"
              f"{r['dR_mac']:>+9.4f}{r['dR_other']:>+9.4f}{r['ddR']:>+9.4f}{sp}{d1}")
    if out["missing"]:
        print(f"\nnot evaluated yet: {', '.join(out['missing'])}")
    print(f"\nverdict: {verdict}\n  {note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
