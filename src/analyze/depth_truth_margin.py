#!/usr/bin/env python
"""Per-question truth margin on the forget set, for the unlearning-depth sweep and the target.

What it computes: for each forget-set question, the mean loss of the perturbed (wrong) answers minus
the loss of the true answer, on five models -- the GradDiff seed-0 model unlearned for 10, 20, 30
and 45 epochs, and the target. The depth sweep's bounded forget-set score sits at its floor from 20
epochs on, so whether unlearning keeps going after that score stops moving is read from this
unbounded quantity instead.

Input: TOFU_EVAL.json in each of the five evaluation directories named in WANTED, specifically the
per-question `value_by_index` of forget_Q_A_Prob and forget_Q_A_PERT_Prob. The directories are read
from IMU_EVAL_DIR, else data/eval when it exists, else the evaluation harness's saves/eval. A
released data/eval holds only summaries, so point IMU_EVAL_DIR at a tree with the full per-question
files.

Output: results/depth_truth_margin.json -- the per-question differences for each model, plus _meta.
It exits non-zero, and writes nothing, if any of the five records is missing or their question
counts differ.

Why a reduction: the five per-question files are 1.7 to 2.8 MB each, about 11 MB against a released
data tree of 7 MB, for one comparison. The reduction is the one analysis/compute_numbers.py applies, and
the number build reads its output like any other result file. It stores the per-question differences
rather than their mean, so the number build still computes the margins it compares, and the ordering
check is a computation over shipped data rather than a re-reading of a stored answer.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
_DATA = ROOT / "data"
EVAL = Path(os.environ.get("IMU_EVAL_DIR") or (
    _DATA / "eval" if (_DATA / "eval").is_dir()
    else os.environ["IMU_OU"] + "/saves/eval"))

# The sweep's four depths plus the target the margins are read against. Must match the five
# directories analysis/compute_numbers.py names for the same check.
WANTED = {"e10": "bf16_llama1b_GradDiff_s0",
          "e20": "bf16_mac_llama1b_GradDiff_s0_e20",
          "e30": "bf16_mac_llama1b_GradDiff_s0_e30",
          "e45": "bf16_mac_llama1b_GradDiff_s0_e45",
          "mt": "llama1b_target_fullmet"}


def per_question_margin(name: str):
    """The same reduction analysis/compute_numbers.py applies, kept identical on purpose."""
    c = EVAL / name / "TOFU_EVAL.json"
    if not c.is_file():
        return None
    d = json.loads(c.read_text())
    need = ("forget_Q_A_Prob", "forget_Q_A_PERT_Prob")
    if not all(k in d for k in need):
        return None
    by_t = d["forget_Q_A_Prob"]["value_by_index"]
    by_f = d["forget_Q_A_PERT_Prob"]["value_by_index"]
    idx = sorted(by_t, key=lambda x: int(x))
    t = np.array([by_t[i]["avg_loss"] for i in idx])
    f = np.array([np.mean(by_f[i]["avg_loss"]) for i in idx])
    return (f - t).tolist()


def main() -> int:
    out, missing = {}, []
    for key, name in WANTED.items():
        v = per_question_margin(name)
        if v is None:
            missing.append(name)
            continue
        out[key] = v
    if missing:
        print("!! no per-question record for: " + ", ".join(missing))
        print("   the number build then skips the margin check rather than reporting a partial one")
        return 1
    n = {len(v) for v in out.values()}
    if len(n) != 1:
        print(f"!! the five checkpoints do not share a question count: {sorted(n)}")
        return 1
    out["_meta"] = {"metric": "forget_Q_A_Prob minus forget_Q_A_PERT_Prob, per question",
                    "n": n.pop(), "dirs": WANTED}
    p = ROOT / "results" / "depth_truth_margin.json"
    p.write_text(json.dumps(out))
    print(f"  {len(WANTED)} of {len(WANTED)} checkpoints, {out['_meta']['n']} questions each")
    print(f"wrote {p} ({p.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
