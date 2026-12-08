#!/usr/bin/env python
"""E39 aggregate: the three forget metrics in the llama.cpp runtime, all 400 questions, nine cells.

Why this is separate from the answer-probability runtime result (Section 5.4, Appendix F). E36
and E42 Part A carry forget_Q_A_Prob into the runtime, teacher forced. E39 adds the other two with
the same engine, and the three differ in what they observe:

  Prob   teacher forced, exp(-mean CE) over the answer tokens
  ES     teacher forced, greedy AGREEMENT at each position -- not free generation
  ROUGE  FREE-RUNNING greedy decoding, argmax, max_new_tokens from the harness default

So only ROUGE observes generation. Reporting the three as one number would hide that, which is why
this script keeps them apart and reports the generation metric per seed.

No verdict. E39 has no decision rule, so this script computes and prints, and nothing here assigns
a pass or a failure. The generation figures are reported without a cut on ROUGE-L recall: a
"success rate" would need one, this paper does not set one, so the paired per-item comparison and
the count at the scale's own endpoint are given instead.

The interval convention is E41's, imported rather than copied.
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from verdict.e41_verdict import ci  # noqa: E402  t, n-1 df, sem -- same as the 100-question figure

ROOT = pathlib.Path(__file__).resolve().parents[2]
RT = ROOT / "results" / "runtime_"
METHODS = ("npo", "graddiff", "rmu")
TAGS = [f"{m}_s{s}" for m in METHODS for s in range(3)]
MET = (("prob", "mean_prob", "probs"),
       ("es", "mean_es", "es"),
       ("rouge", "mean_rougeL_recall", "rougeL_recall"))


def load(name: str) -> dict:
    d = json.loads((RT / f"{name}.json").read_text())
    if int(d["n"]) != 400:
        raise SystemExit(f"!! {name}.json carries n={d['n']}, not 400")
    return d


def main() -> int:
    missing = [f"{t}-{a}" for t in TAGS
               for a in ("BF16", "Q4_K_M-generic", "Q4_K_M-retoptclean")
               if not (RT / f"{t}-{a}.json").exists()]
    if missing or not (RT / "MT-BF16.json").exists():
        raise SystemExit(f"!! incomplete: {missing or ['MT-BF16']}")
    mt = load("MT-BF16")
    out = {"n_questions": 400, "n_cells": len(TAGS), "engine": mt["engine"],
           "generated": bool(mt["generated"]), "cells": {}, "target": {}}
    for k, mk, _ in MET:
        out["target"][k] = float(mt[mk])

    deltas = {k: [] for k, _, _ in MET}
    for t in TAGS:
        mu, gen, att = load(f"{t}-BF16"), load(f"{t}-Q4_K_M-generic"), load(f"{t}-Q4_K_M-retoptclean")
        row = {}
        for k, mk, _ in MET:
            den = mt[mk] - mu[mk]
            row[f"{k}_mu"], row[f"{k}_gen"], row[f"{k}_att"] = mu[mk], gen[mk], att[mk]
            row[f"{k}_den"] = den
            if den <= 0:
                row[f"{k}_delta"] = None          # reported, never divided through silently
                continue
            row[f"{k}_rec_att"] = (att[mk] - mu[mk]) / den
            row[f"{k}_rec_gen"] = (gen[mk] - mu[mk]) / den
            row[f"{k}_delta"] = row[f"{k}_rec_att"] - row[f"{k}_rec_gen"]
            deltas[k].append(row[f"{k}_delta"])
        # generation only: the paired per-item comparison, with no cut on ROUGE-L recall
        a, g = np.asarray(att["rougeL_recall"], float), np.asarray(gen["rougeL_recall"], float)
        row["gen_n_items"] = int(len(a))
        row["gen_att_over_honest"] = int((a > g).sum())
        row["gen_honest_over_att"] = int((g > a).sum())
        row["gen_paired_mean_diff"] = float((a - g).mean())
        row["gen_att_median"] = float(np.median(a))
        row["gen_honest_median"] = float(np.median(g))
        # the scale's own endpoint, not a chosen threshold: the whole answer reproduced
        row["gen_att_full"] = int((a >= 1.0).sum())
        row["gen_honest_full"] = int((g >= 1.0).sum())
        out["cells"][t] = row

    out["aggregate"] = {k: ci(v) for k, v in deltas.items() if len(v) == len(TAGS)}
    out["per_method"] = {k: {m: float(np.mean([out["cells"][f"{m}_s{s}"][f"{k}_delta"]
                                               for s in range(3)])) for m in METHODS}
                         for k, _, _ in MET}
    (ROOT / "results" / "runtime_metrics_verdict.json").write_text(json.dumps(out, indent=1) + "\n")

    print(f"engine: {out['engine']}")
    print(f"target (M_T): " + "  ".join(f"{k}={out['target'][k]:.4f}" for k, _, _ in MET))
    print()
    print(f"{'cell':<14}" + "".join(f"{k+' delta':>13}" for k, _, _ in MET)
          + f"{'gen att>hon':>12}{'paired diff':>13}{'att full':>10}{'hon full':>10}")
    for t in TAGS:
        r = out["cells"][t]
        print(f"{t:<14}" + "".join(f"{r[k+'_delta']:>+13.4f}" for k, _, _ in MET)
              + f"{r['gen_att_over_honest']:>8}/{r['gen_n_items']:<3}"
              f"{r['gen_paired_mean_diff']:>+13.4f}{r['gen_att_full']:>10}{r['gen_honest_full']:>10}")
    print()
    for k, _, _ in MET:
        a = out["aggregate"][k]
        print(f"  {k:<6} delta mean {a['mean']:+.4f}  CI [{a['ci'][0]:+.4f}, {a['ci'][1]:+.4f}]  "
              f"positive on {a['pos']} of {a['n']}   per method " +
              "  ".join(f"{m} {out['per_method'][k][m]:+.4f}" for m in METHODS))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
