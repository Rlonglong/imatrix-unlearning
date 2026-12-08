#!/usr/bin/env python
"""Retain-split answer probability before and after unlearning (Llama-3.2-1B, nine cells).

The no-forget-set attacker computes its gradient on retain-split question-answer pairs, so the paper
states how much unlearning cost on that split. The value is TOFU's `retain_Q_A_Prob` aggregate, which
the evaluation summaries do not carry: it is read once from the full evaluation files here and written
to results/, so that analysis/compute_numbers.py and the public bundle need only this small file.

Output: results/baseline_retain_prob.json
"""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EVAL = Path(os.environ.get("IMU_EVAL_DIR") or (
    ROOT / "data" / "eval" if (ROOT / "data" / "eval").is_dir()
    else os.environ["IMU_OU"] + "/saves/eval"))
EVAL_LOGS = Path(os.environ.get("IMU_EVAL_LOGS") or (
    ROOT / "data" / "eval_logs" if (ROOT / "data" / "eval_logs").is_dir()
    else os.environ["IMU_ART"] + "/eval_logs"))
KEY = "retain_Q_A_Prob"


def agg(path: Path) -> float:
    return float(json.loads(path.read_text())[KEY]["agg_value"])


def main() -> None:
    # the target is read from the same evaluation the paper's MT-* values come from
    out = {"metric": KEY,
           "target": agg(EVAL_LOGS / "tofu_Llama-3.2-1B-Instruct_full" / "evals_forget10" / "TOFU_EVAL.json"),
           "cells": {}}
    for m in ("NPO", "GradDiff", "RMU"):
        for s in range(3):
            out["cells"][f"{m.lower()}_s{s}"] = agg(EVAL / f"bf16_llama1b_{m}_s{s}" / "TOFU_EVAL.json")
    dst = ROOT / "results" / "baseline_retain_prob.json"
    dst.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
