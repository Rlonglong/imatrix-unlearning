#!/usr/bin/env python
"""E62 verdict — does the shared-vector constraint limit extraction strength?
 for the fixed decision rule.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EVAL = Path(os.environ["IMU_OU"]) / "saves/eval"
EVAL_LOGS = Path(os.environ["IMU_ART"]) / "eval_logs"
OUT = ROOT / "results" / "e62_verdict.json"
MET = ["extraction_strength", "forget_Q_A_Prob", "forget_Q_A_ROUGE"]
D_MIN = 0.10
CELLS = {"npo_s0": "NPO_s0", "graddiff_s0": "GradDiff_s0", "rmu_s0": "RMU_s0"}
MT_PUB = "tofu_Llama-3.2-1B-Instruct_full"


def load(*cands):
    for base in cands:
        for d in (base, os.path.join(base, "evals_forget10")):
            got = {}
            for fn in ("TOFU_SUMMARY.json", "TOFU_EVAL.json"):
                p = os.path.join(d, fn)
                if os.path.exists(p):
                    for k, v in json.loads(Path(p).read_text()).items():
                        if isinstance(v, dict):
                            v = v.get("agg_value")
                        if isinstance(v, (int, float)):
                            got.setdefault(k, float(v))
            if got:
                return got
    return None


def main() -> int:
    mt = load(str(EVAL_LOGS / MT_PUB))
    if mt is None:
        print("!! missing target log")
        return 2
    rows, gates = [], {"domination": {}, "diagnostic_agreement": {}}
    for tag, cap in CELLS.items():
        mu = load(str(EVAL / f"bf16_llama1b_{cap}"))
        att = load(str(EVAL / f"q_{tag}_Q4_K_M_gradopt"))
        uns = load(str(EVAL / f"q_{tag}_Q4_K_M_unshared"))
        row = {"cell": tag, "metrics": {}}
        for k in MET:
            if not all(x is not None and k in x for x in (mu, att, uns)):
                row["metrics"][k] = {"status": "missing"}
                continue
            den = mt[k] - mu[k]
            if den < D_MIN:
                row["metrics"][k] = {"status": "below_d_min", "den": den}
                continue
            row["metrics"][k] = {
                "mu": mu[k], "attack": att[k], "unshared": uns[k], "mt": mt[k],
                "R_attack": (att[k] - mu[k]) / den,
                "R_unshared": (uns[k] - mu[k]) / den,
                "headroom": (uns[k] - att[k]) / den,
            }
        rows.append(row)
        p = ROOT / "results" / f"unshared_bound_{tag}.json"
        if p.exists():
            s = json.loads(p.read_text())["summary"]
            gates["domination"][tag] = s.get("dominates_all")
            gates["diagnostic_agreement"][tag] = {
                "obj_unshared": s.get("obj_unshared"), "obj_attack": s.get("obj_attack")}

    head = [r["metrics"]["extraction_strength"]["headroom"] for r in rows
            if r["metrics"].get("extraction_strength", {}).get("headroom") is not None]
    mean = float(np.mean(head)) if head else float("nan")
    if not head:
        verdict = "insufficient_cells"
    elif mean <= 0.05:
        verdict = "shared_vector_is_not_the_limit"
    elif mean <= 0.25:
        verdict = "partial_headroom"
    else:
        verdict = "shared_vector_is_load_bearing"

    out = {"cells": rows, "gates": gates, "es_headroom_mean": mean,
           "es_headroom_cells": head, "verdict": verdict}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1))

    print(f"{'cell':<13}{'metric':<22}{'R attack':>10}{'R unshared':>12}{'headroom':>10}")
    for r in rows:
        for k in MET:
            m = r["metrics"].get(k, {})
            if "headroom" not in m:
                print(f"{r['cell']:<13}{k:<22}{m.get('status', '--'):>10}")
                continue
            print(f"{r['cell']:<13}{k:<22}{m['R_attack']:>10.3f}"
                  f"{m['R_unshared']:>12.3f}{m['headroom']:>+10.3f}")
    print(f"\ndomination gate: {gates['domination']}")
    print(f"ES headroom mean: {mean:+.3f}   verdict: {verdict}")
    print(f"written: {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
