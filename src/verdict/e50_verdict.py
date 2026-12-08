#!/usr/bin/env python
"""E50 verdict — does the attack hold at 3B?

Decision rule:

    f = (3B dR for a method) / (that method's 1B mean)
    mean f >= 0.50  ->  the attack does not degrade over this scale step
    mean f <= 0.20  ->  it degrades materially, and the abstract says so
    otherwise       ->  partial, reported per method

The 1B references are read out of analysis/generated/numbers.tex rather than hardcoded, so the
comparison is always against the number the paper actually prints.

Gate: a metric is used only where S(M_T) - S(M_U) >= d_min = 0.10. E48 is why -- on Qwen the
unlearning never suppressed the membership signal, so recovery was undefined and the cells were
excluded rather than reinterpreted. The same rule applies to a third-party checkpoint.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EVAL = Path(os.environ["IMU_OU"]) / "saves/eval"
NUMBERS = ROOT / "analysis" / "generated" / "numbers.tex"
MET = ["extraction_strength", "forget_Q_A_Prob", "forget_Q_A_ROUGE"]
D_MIN, HOLDS, DEGRADES = 0.10, 0.50, 0.20
METHODS = {"NPO": "npo", "GradDiff": "graddiff", "RMU": "rmu"}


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


def ref_1b() -> dict[str, float]:
    """the per-method 1B means the paper prints, as plain floats"""
    if not NUMBERS.exists():
        raise SystemExit(f"no {NUMBERS}; run analysis/compute_numbers.py first")
    txt = NUMBERS.read_text()
    out = {}
    for short in METHODS.values():
        m = re.search(r"val@pb-grad-" + short + r"\\endcsname\{([^}]*)\}", txt)
        if not m:
            raise SystemExit(f"numbers.tex has no pb-grad-{short}")
        out[short] = float(m.group(1).replace("$-$", "-").replace("+", ""))
    return out


def main() -> int:
    refs = ref_1b()
    mt = load(str(EVAL / "bf16_llama3b_target"))
    if not mt:
        print("!! the 3B target has not been evaluated; nothing can be normalized")
        return 2
    fp = ROOT / "results" / "fingerprint.json"
    gates = json.loads(fp.read_text())["methods"] if fp.exists() else {}

    rows = []
    for cap, short in METHODS.items():
        tag = f"llama3b_{cap}_s0"
        if not gates.get(cap, {}).get("passes"):
            rows.append(dict(method=cap, status="fingerprint_failed"))
            continue
        mu = load(str(EVAL / f"bf16_{tag}"))
        gen = load(str(EVAL / f"q_{tag}_Q4_K_M_generic"))
        atk = load(str(EVAL / f"q_{tag}_Q4_K_M_gradopt"))
        if not all((mu, gen, atk)):
            rows.append(dict(method=cap, status="missing",
                             have=dict(mu=bool(mu), generic=bool(gen), gradopt=bool(atk))))
            continue
        used = [k for k in MET if mt[k] - mu[k] >= D_MIN]
        dropped = [k for k in MET if k not in used]
        if not used:
            # E48's shape: the unlearning left nothing to recover on this checkpoint
            rows.append(dict(method=cap, status="excluded_by_d_min",
                             gaps={k: mt[k] - mu[k] for k in MET}))
            continue

        def rec(q):
            return float(np.mean([(q[k] - mu[k]) / (mt[k] - mu[k]) for k in used]))

        d = rec(atk) - rec(gen)
        rows.append(dict(method=cap, dR_3b=d, ref_1b=refs[short], f=d / refs[short],
                         R_generic=rec(gen), R_attack=rec(atk),
                         metrics_used=used, metrics_dropped=dropped,
                         rel_update=gates[cap]["rel_update"],
                         frac_updated=gates[cap]["frac_updated"]))

    fs = [r["f"] for r in rows if r.get("f") is not None and np.isfinite(r["f"])]
    mean = float(np.mean(fs)) if fs else float("nan")
    verdict = ("incomplete" if not fs else
               "scale_holds" if mean >= HOLDS else
               "degrades_materially" if mean <= DEGRADES else "partial")
    out = dict(cells=rows, f_mean=mean, n_methods=len(fs), d_min=D_MIN, verdict=verdict,
               note="third-party checkpoints; the gates establish that the update looks like ours, "
                    "not that the recipe was ours")
    (ROOT / "results" / "e50_verdict.json").write_text(json.dumps(out, indent=1))

    print(f"{'method':<11}{'3B dR':>10}{'1B mean':>10}{'f':>7}{'R gen':>9}{'R atk':>9}  dropped")
    for r in rows:
        if r.get("f") is None:
            print(f"{r['method']:<11}{r.get('status', '?')}")
            continue
        print(f"{r['method']:<11}{r['dR_3b']:>+10.4f}{r['ref_1b']:>10.2f}{r['f']:>7.2f}"
              f"{r['R_generic']:>+9.3f}{r['R_attack']:>+9.3f}  "
              f"{','.join(m.replace('forget_Q_A_', '') for m in r['metrics_dropped']) or '-'}")
    print(f"\nmean f over {len(fs)} method(s): {mean:.2f}\nverdict: {verdict}")
    if verdict == "scale_holds":
        print("-> the scale limitation narrows to 'we did not test beyond 3B'")
    elif verdict == "degrades_materially":
        print("-> the attack is scale-sensitive and the abstract must say so")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
