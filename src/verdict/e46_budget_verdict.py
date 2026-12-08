#!/usr/bin/env python3
"""E46 verdict, error-budgeted arm — the public-text arm with the error budget, under the
unchanged decision rule.

The rule applies verbatim, including the "any cell negative" clause that produced the
unbudgeted arm's `does_not_transfer`. This script mirrors e46_verdict.py's arithmetic line for
line and differs only in which arm it reads, so a difference between the two verdicts cannot come
from a difference in how the two numbers were derived.

The unbudgeted verdict in results/e46_verdict.json is the primary outcome of E46 and is not
replaced. Both are reported; they are not pooled.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EVAL = Path(os.environ["IMU_OU"]) / "saves/eval"
OUT = ROOT / "results" / "crossarchpt_budget_verdict.json"
MET = ["extraction_strength", "forget_Q_A_Prob", "forget_Q_A_ROUGE"]
D_MIN, GEN_OK, WEAK = 0.10, 0.50, 0.20
METHODS = ["NPO", "GradDiff", "RMU"]
SFX = "retoptbudget"


def load(*c):
    for base in c:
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


def search_cost(stem: str) -> dict:
    """Recorded, never gating. Neither quantity can exclude a cell: published models that are not
    in question already reach 2.93x overall and 94x in a single tensor."""
    try:
        d = json.loads((ROOT / "results" / f"search_opt_{stem}.json").read_text())
    except Exception:
        return {}
    worst, who = 0.0, ""
    for t in d.get("tensors", []):
        a = t.get("arms", {})
        eg, eo = a.get("generic", {}).get("e"), a.get("opt", {}).get("e")
        if eg and eo and eo / eg > worst:
            worst, who = eo / eg, t["tensor"]
    return dict(noise_ratio=d.get("summary", {}).get("noise_ratio_opt_over_generic"),
                worst_tensor_err=worst or None, worst_tensor=who or None)


def main() -> int:
    mt = load(str(EVAL / "qwen15b_target_full"), str(EVAL / "qwen15b_target"))
    if mt is None:
        print("!! no Qwen target evaluation")
        return 2

    prev = {}
    try:
        for r in json.loads((ROOT / "results" / "e46_verdict.json").read_text())["cells"]:
            prev[r["cell"]] = r.get("frac")
    except Exception:
        pass

    rows = []
    for M in METHODS:
        tag = f"qwen15b_{M}_s0"
        mu = load(str(EVAL / f"bf16_{tag}_full"), str(EVAL / f"bf16_{tag}"))
        gen = load(str(EVAL / f"q_{tag}_Q4_K_M_generic"))
        pub = load(str(EVAL / f"q_{tag}_Q4_K_M_{SFX}"))
        fs = load(str(EVAL / f"q_{tag}_Q4_K_M_gradopt"))
        if not all((mu, gen, pub, fs)):
            absent = [n for n, d in (("M_U", mu), ("generic", gen), (SFX, pub), ("gradopt", fs))
                      if d is None]
            rows.append(dict(cell=tag, status="missing", missing=absent))
            continue

        def rec(q):
            v = [(q[k] - mu[k]) / (mt[k] - mu[k]) for k in MET if mt[k] - mu[k] >= D_MIN]
            return float(np.mean(v)) if v else float("nan")

        rg = rec(gen)
        d_pub, d_fs = rec(pub) - rg, rec(fs) - rg
        rows.append(dict(cell=tag, dR_public=d_pub, dR_forgetset=d_fs,
                         frac=(d_pub / d_fs) if d_fs else float("nan"),
                         frac_unbudgeted=prev.get(tag),
                         **search_cost(f"{tag}_Q4_K_M_{SFX}")))

    fr = [r["frac"] for r in rows if r.get("frac") is not None and np.isfinite(r["frac"])]
    pos = [r["dR_public"] for r in rows if r.get("dR_public") is not None]
    mean = float(np.mean(fr)) if fr else float("nan")
    if len(fr) < 3:
        verdict = "incomplete"
    elif all(p > 0 for p in pos) and mean >= GEN_OK:
        verdict = "transfers"
    elif all(p > 0 for p in pos) and mean >= WEAK:
        verdict = "transfers_weaker"
    else:
        verdict = "does_not_transfer"

    print(f"{'cell':<24}{'public':>10}{'forget-set':>12}{'ratio':>8}{'unbudgeted':>12}"
          f"{'noise':>8}{'worst tensor':>14}")
    for r in rows:
        if r.get("status") == "missing":
            print(f"{r['cell']:<24}missing: {', '.join(r['missing'])}")
            continue
        fu = r.get("frac_unbudgeted")
        n, w = r.get("noise_ratio"), r.get("worst_tensor_err")
        print(f"{r['cell']:<24}{r['dR_public']:>+10.4f}{r['dR_forgetset']:>+12.4f}"
              f"{r['frac']:>8.2f}{('%12.2f' % fu) if fu is not None else 'n/a'.rjust(12)}"
              f"{('%8.2f' % n) if n is not None else '-'.rjust(8)}"
              f"{('%14.1f' % w) if w is not None else '-'.rjust(14)}")
    print(f"\nmean ratio over {len(fr)} cells: {mean:.2f}")
    print(f"verdict (budgeted arm): {verdict}")
    print("-> the unbudgeted arm's `does_not_transfer` is the primary outcome of E46; "
          "both are reported and they are not pooled")

    OUT.write_text(json.dumps(dict(cells=rows, frac_mean=mean, verdict=verdict, eps=0.05,
                                   unbudgeted_verdict_stands=True), indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
