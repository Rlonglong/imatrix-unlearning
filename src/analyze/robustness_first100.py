#!/usr/bin/env python
"""E42 Part A: the no-forget-set attacker's runtime recovery over all 400 forget-set questions.

Why. The rewording probes use all 400 forget-set questions, so a runtime recovery read on the
first 100 alone would leave open whether the remaining 300 hold. E42 collects the ten BF16
readings and the eighteen quantized ones at 400 questions; this forms the same quantity from them.

What this does NOT extend. results/scopeclosure_runtime/ holds three arms per model -- retoptclean
(attacked), generic (honest) and bf16 (M_U) -- plus the target. There is no gradopt arm, so the
REFERENCE attacker's runtime figure and the runtime-against-dequantized paired comparison stay at
100 questions. Only the no-forget-set attacker, the one the paper leads with, moves to 400.

The statistic is E41's, imported rather than copied, so "the same quantity at a different question
count" is a property of the code and not a claim in a comment.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from verdict.e41_verdict import ci  # noqa: E402  the 100-question convention: t, n-1 df, sem

ROOT = Path(__file__).resolve().parents[2]
RT = ROOT / "results" / "scopeclosure_runtime"
TAGS = [f"{m}_s{s}" for m in ("npo", "graddiff", "rmu") for s in range(3)]


def _p(name: str) -> float:
    d = json.loads((RT / f"{name}.json").read_text())
    if int(d["n"]) != 400:
        raise SystemExit(f"!! {name}.json carries n={d['n']}, not 400; the arms must share one question set")
    return float(d["mean_prob"])


def main() -> int:
    missing = [f"{t}-{a}" for t in TAGS for a in ("retoptclean", "generic", "bf16")
               if not (RT / f"{t}-{a}.json").exists()]
    if missing or not (RT / "MT-bf16.json").exists():
        raise SystemExit(f"!! incomplete at 400 questions: {missing or ['MT-bf16']}")
    p_mt = _p("MT-bf16")
    rows, run_d = {}, []
    for t in TAGS:
        p_att, p_gen, p_mu = _p(f"{t}-retoptclean"), _p(f"{t}-generic"), _p(f"{t}-bf16")
        den = p_mt - p_mu
        rec_att, rec_gen = (p_att - p_mu) / den, (p_gen - p_mu) / den
        run_d.append(rec_att - rec_gen)
        rows[t] = dict(p_att=p_att, p_gen=p_gen, p_mu=p_mu, p_mt=p_mt, den=den,
                       rec_att=rec_att, rec_gen=rec_gen, rec_delta=rec_att - rec_gen)
    out = {"n_questions": 400, "arms": ["retoptclean", "generic", "bf16"], "attacker": "no_forget_set",
           "cells": rows, "runtime_rec_delta": ci(run_d),
           "per_method": {m: float(np.mean(run_d[i * 3:(i + 1) * 3]))
                          for i, m in enumerate(("npo", "graddiff", "rmu"))}}
    # The 100-question figure this replaces, carried alongside so the comparison is not retyped.
    e49 = json.loads((ROOT / "results" / "e41_verdict.json").read_text())
    out["at_100"] = {"runtime_rec_delta": e49["runtime_rec_delta"], "per_method":
                     {m: v["runtime"] for m, v in e49["per_method"].items()}}
    (ROOT / "results" / "e42_verdict.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "cells"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
