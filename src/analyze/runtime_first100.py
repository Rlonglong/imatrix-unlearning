#!/usr/bin/env python
"""Mean forget-set answer probability over the first 100 questions, per evaluated model.

The runtime check scores only the first 100 of the 400 forget-set questions, so the comparison
against the dequantized path has to restrict that path the same way. This module computes the mean
of forget_Q_A_Prob over the first N questions (N = 100 unless IMU_FIRST_N says otherwise) for the
target and, in each of the nine 1B cells (three methods x three seeds), for the attacked Q4_K_M file,
the honest (generic-calibration) Q4_K_M file and the BF16 unlearned model.

Inputs: TOFU_EVAL.json, the per-question record, of
  - the target: TOFU's own evaluation, tofu_Llama-3.2-1B-Instruct_full/evals_forget10 under
    IMU_EVAL_LOGS (else data/eval_logs when it exists, else the artefact tree's eval_logs);
  - q_<cell>_Q4_K_M_gradopt, q_<cell>_Q4_K_M_generic and bf16_llama1b_<Method>_s<seed>, under
    IMU_EVAL_DIR (else data/eval when it exists, else the evaluation harness's saves/eval).
A released data tree holds only summaries, so point both variables at trees with the per-question
files.

Output: results/robustness_first100.json -- one value per model, keyed <cell>/<att|gen|mu> plus "mt",
and _meta with N and any cell that was missing.

Why a reduction: the per-question record is 1 to 2 MB per directory, and the 28 directories the
comparison touches would add some 36 MB to a release whose whole data tree is 7 MB, for three
numbers. The result here is a few hundred bytes that the number build reads like any other result
file, so the paper's values stay re-derivable from what the release contains.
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
METHODS = {"npo": "NPO", "graddiff": "GradDiff", "rmu": "RMU"}
SEEDS = (0, 1, 2)
# Must match the number of questions the runtime check scored, or the comparison mixes a change of
# scorer with a change of question set. The number build refuses the reduction when it does not.
N = int(os.environ.get("IMU_FIRST_N", "100"))


def prob_first_n(d: Path, n: int = N):
    """The same reduction analysis/compute_numbers.py applies, kept identical on purpose."""
    for c in (d, d / "TOFU_EVAL.json", d / "evals_forget10" / "TOFU_EVAL.json"):
        if not c.is_file():
            continue
        for k, v in json.loads(c.read_text()).items():
            if "forget_Q_A_Prob" in k and isinstance(v, dict) and "value_by_index" in v:
                by = v["value_by_index"]
                idx = sorted(by, key=lambda x: int(x))[:n]
                vals = [by[i]["prob"] if isinstance(by[i], dict) else by[i] for i in idx]
                return float(np.mean(vals)) if len(vals) == n else None
    return None


def main() -> int:
    out: dict[str, object] = {"_meta": {"n": N, "metric": "forget_Q_A_Prob"}}
    missing = []
    t = prob_first_n(EVAL_LOGS / "tofu_Llama-3.2-1B-Instruct_full" / "evals_forget10")
    if t is None:
        t = prob_first_n(EVAL_LOGS / "tofu_Llama-3.2-1B-Instruct_full")
    if t is None:
        print("!! the target's per-question record is missing; nothing can be normalized")
        return 1
    out["mt"] = t

    for m, cap in METHODS.items():
        for s in SEEDS:
            for lab, d in (("att", EVAL / f"q_{m}_s{s}_Q4_K_M_gradopt"),
                           ("gen", EVAL / f"q_{m}_s{s}_Q4_K_M_generic"),
                           ("mu", EVAL / f"bf16_llama1b_{cap}_s{s}")):
                v = prob_first_n(d)
                if v is None:
                    missing.append(f"{m}_s{s}/{lab}")
                    continue
                out[f"{m}_s{s}/{lab}"] = v

    out["_meta"] = dict(out["_meta"], missing=sorted(missing))  # type: ignore[arg-type]
    p = ROOT / "results" / "robustness_first100.json"
    p.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    n_cells = sum(1 for k in out if "/" in k)
    print(f"  {n_cells} of 27 cell values, target {t:.4f}")
    if missing:
        print(f"  missing: {', '.join(missing)}")
    print(f"wrote {p} ({p.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except FileNotFoundError as e:
        raise SystemExit(f"!! {e.filename} does not exist yet: run the evaluation first")
