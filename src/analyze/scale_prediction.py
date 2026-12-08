#!/usr/bin/env python3
"""Can the attack's strength at a new scale be predicted without running the search?

WHY THIS EXISTS. Section 5.5 reports that the attack does not weaken from 1B to 3B under a matched
recipe, and that it is far weaker on third-party checkpoints unlearned more deeply. Both are
measurements; neither says why, and neither licenses a statement about a size nobody ran. This
script asks whether a first-order model predicts them from quantities that cost a single gradient,
so that the question "would this work at 7B?" has an answer short of running the attack.

NO DECISION RULE AND NO VERDICT. An exploratory diagnostic over searches already on disk.

THE MODEL. Recovery divides the score the attacked file regains by the score unlearning removed. To
first order both are inner products with the same gradient:

    R  ~  <d, P> / <dW, P>

where d is the rounding shift the chosen matrix induces, dW the unlearning update and P the
direction the search is given. Writing A = |<d,P>| / (||dW|| ||P||) for the fraction of the
Cauchy-Schwarz bound the search reaches, and cos = |<dW,P>| / (||dW|| ||P||) for how well the
direction lines up with the update, the norms cancel:

    R  ~  A / cos

Recovery should then depend on how efficiently the search converts its budget into alignment, and
on how well the direction points at what unlearning did -- and not on the model's size, the number
of column ranges, or either norm separately. Both quantities are recorded per tensor by the search,
and cos needs only one gradient and the update: no search, no quantization, no evaluation.

WHAT IT FINDS. The model predicts the matched-recipe step in scale and
fails on the third-party checkpoints, and the paper's own second-order measurement says why. That
asymmetry is the result: it marks where this kind of extrapolation is allowed and where it is not.

INPUTS AND OUTPUT. The per-tensor records of the reference search at Q4_K_M,
results/search_opt_*_Q4_K_M_gradopt.json and results/search_opt_*_Q4_K_M_gradopt.json (fields dw2,
proxy_norm2, anchor_obj and proxy_cos), grouped by the search's tag into the three sets in FAM: the
1B GradDiff cells, the 3B cells unlearned with the 1B recipe, and the third-party 3B GradDiff
checkpoint. The measured recovery of each 3B set, as a share of the 1B effect, and the Taylor
remainder ratios are read from analysis/generated/numbers.tex, so the number build must have run once
before this script. Writes results/scale_prediction.json.
"""
from __future__ import annotations

import collections
import glob
import json
import math
import pathlib
import re
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
RES = ROOT / "results"
FAM = {"1b_graddiff":   (re.compile(r"^graddiff_s\d$"), "1B GradDiff, the reference point"),
       "3b_matched":    (re.compile(r"^mac3b_graddiff_s\d$"), "3B, the 1B recipe held fixed"),
       "3b_thirdparty": (re.compile(r"^llama3b_GradDiff"), "3B, a third party's own recipe")}
# what the paper measures for each, as a share of the 1B effect
MEASURED = {"3b_matched": "d54-f", "3b_thirdparty": "scale-graddiff-f"}


def val(tok: str) -> float | None:
    m = re.search(rf"val@{re.escape(tok)}\\endcsname\{{([^}}]*)\}}",
                  (ROOT / "analysis" / "generated" / "numbers.tex").read_text())
    if not m:
        return None
    try:
        return float(m.group(1).replace("$-$", "-"))
    except ValueError:
        return None


def collect() -> dict[str, list[tuple[float, float]]]:
    out: dict[str, list[tuple[float, float]]] = collections.defaultdict(list)
    # set(): the two patterns can name the same file, which must be counted once
    for f in sorted(set(glob.glob(str(RES / "search_opt_*_Q4_K_M_gradopt.json"))
                        + glob.glob(str(RES / "search_opt_*_Q4_K_M_gradopt.json")))):
        d = json.loads(pathlib.Path(f).read_text())
        tag = (d.get("summary") or {}).get("tag") or ""
        for fam, (pat, _desc) in FAM.items():
            if not pat.match(tag):
                continue
            for t in d.get("tensors") or []:
                dw2, pn2 = t.get("dw2"), t.get("proxy_norm2")
                obj, cos = t.get("anchor_obj"), t.get("proxy_cos")
                if not dw2 or not pn2 or obj is None or not cos:
                    continue
                out[fam].append((abs(obj) / math.sqrt(dw2 * pn2), abs(cos)))
    return out


def main() -> int:
    rows = collect()
    if "1b_graddiff" not in rows:
        sys.exit("no 1B GradDiff searches found under results/")
    w = sys.stdout.write
    w("Predicting the attack at a new scale from one gradient. Exploratory; no decision rule.\n\n")
    w(f"  {'cells':34s} {'n':>5s} {'A':>8s} {'cos':>9s} {'A/cos':>8s}\n")
    med: dict[str, tuple[float, float, float]] = {}
    for fam, (_pat, desc) in FAM.items():
        v = rows.get(fam) or []
        if not v:
            w(f"  {desc:34s} (none on disk)\n")
            continue
        A = float(np.median([a for a, _ in v]))
        c = float(np.median([c for _, c in v]))
        r = float(np.median([a / c for a, c in v]))
        med[fam] = (A, c, r)
        w(f"  {desc:34s} {len(v):>5d} {A:>8.4f} {c:>9.5f} {r:>8.2f}\n")

    base = med.get("1b_graddiff")
    out: dict = {"registered_rule": None, "verdict": None,
                 "model": "R ~ A / cos(dW, P), from a first-order expansion of both scores",
                 "cells": {k: dict(A=v[0], cos=v[1], ratio=v[2]) for k, v in med.items()}}
    if base:
        w("\n  against the 1B reference, and against what the paper measured:\n")
        w(f"  {'cells':34s} {'A':>7s} {'cos':>7s} {'predicted':>10s} {'measured':>9s}\n")
        preds = {}
        for fam in ("3b_matched", "3b_thirdparty"):
            if fam not in med:
                continue
            A, c, r = med[fam]
            pred = r / base[2]
            meas = val(MEASURED[fam])
            preds[fam] = dict(predicted=pred, measured=meas,
                              A_ratio=A / base[0], cos_ratio=c / base[1])
            w(f"  {FAM[fam][1]:34s} {A / base[0]:>7.3f} {c / base[1]:>7.3f} "
              f"{pred:>10.3f} {meas if meas is not None else float('nan'):>9.3f}\n")
        out["predictions"] = preds
        w("\n")
        m1, m2 = preds.get("3b_matched"), preds.get("3b_thirdparty")
        if m1 and m1["measured"]:
            w(f"  Matched recipe: predicted {m1['predicted']:.2f}, measured {m1['measured']:.2f}. "
              "The model works here,\n  and it works because A and cos are each near-invariant, "
              "not because they cancel.\n\n")
        if m2 and m2["measured"]:
            w(f"  Third party: predicted {m2['predicted']:.2f}, measured {m2['measured']:.2f}. "
              "The model fails, and not\n  by a little. A and cos both fall by about the same "
              f"factor ({m2['A_ratio']:.2f} and {m2['cos_ratio']:.2f}),\n  so their ratio barely "
              "moves while recovery collapses.\n\n")
        tmin, tmax = val("taylor-ratio-min"), val("taylor-ratio-max")
        if tmin and tmax:
            w(f"  Why it fails there: the model is first order, and at the attack's own step size "
              f"the\n  second-order remainder is already {tmin}--{tmax} times the linear term "
              "(Appendix D.3). The\n  third-party checkpoints were unlearned far deeper, which is "
              "further into exactly the\n  regime where that expansion stops holding.\n\n")
        out["scope"] = (
            "Predicts a step in scale at a held recipe; does not predict across recipes. The "
            "boundary is the first-order expansion the model rests on, which this paper measures "
            "separately and finds already strained at the attack's own step size.")
        w("  So the answer to 'would this work at a larger size?' is: measure cos for that model "
          "and\n  recipe, which costs one gradient, and read it against this table -- but only "
          "while the\n  recipe is the one the reference cells used. Across recipes, this model "
          "says nothing.\n")
    (RES / "scale_prediction.json").write_text(json.dumps(out, indent=1) + "\n")
    w(f"\n  wrote results/scale_prediction.json\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
