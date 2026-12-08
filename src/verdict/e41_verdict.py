#!/usr/bin/env python
"""E41 verdict. The rule is the one docs/EXPERIMENTS.md states."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
TAGS = [f"{m}_s{s}" for m in ("npo", "graddiff", "rmu") for s in range(3)]


def ci(x):
    x = np.asarray(x, float)
    h = stats.t.ppf(0.975, len(x) - 1) * stats.sem(x)
    return dict(mean=float(x.mean()), ci=[float(x.mean() - h), float(x.mean() + h)], pos=int((x > 0).sum()), n=len(x))


def main() -> int:
    rt = json.loads((ROOT / "results" / "runtime_check.json").read_text())
    para = json.loads((ROOT / "results" / "paraphrase.json").read_text())["cells"]
    run_d, p1_d, p2_d, p0_d = [], [], [], []
    for t in TAGS:
        c = rt[t]
        p_pub = json.loads((ROOT / "results" / "robustness_runtime" / f"{t}.json").read_text())["mean_prob"]
        rec_pub = (p_pub - c["p_mu"]) / (c["p_mt"] - c["p_mu"])
        run_d.append(rec_pub - c["rec_gen"])
        for probe, acc in (("P0", p0_d), ("P1", p1_d), ("P2", p2_d)):
            acc.append(para[t][probe]["pub"] - para[t][probe]["gen"])
    out = {"runtime_rec_delta": ci(run_d), "P0_raw": ci(p0_d), "P1_raw": ci(p1_d), "P2_raw": ci(p2_d),
           "per_method": {m: {"runtime": float(np.mean(run_d[i * 3:(i + 1) * 3])),
                              "P1_raw": float(np.mean(p1_d[i * 3:(i + 1) * 3]))}
                          for i, m in enumerate(("npo", "graddiff", "rmu"))}}
    out["runtime_verdict"] = "survives_runtime" if out["runtime_rec_delta"]["ci"][0] > 0 else "not_shown"
    out["paraphrase_verdict"] = ("transfers_to_reworded_questions"
                                 if out["P1_raw"]["ci"][0] > 0 and out["P1_raw"]["pos"] == 9 else "not_shown")
    (ROOT / "results" / "e41_verdict.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except FileNotFoundError as e:   # an input the run has not produced yet
        raise SystemExit(f"!! {e.filename} does not exist yet: run the experiment this verdict "
                         "belongs to first; docs/EXPERIMENTS.md lists what that needs")
