#!/usr/bin/env python3
"""E38 — is the recovery specific to the TRUE answer, or does it lift everything on the topic?

The decision rule is in docs/EXPERIMENTS.md.

The statistic, per forget question i:

    margin_i = mean_j NLL(perturbed answer j) - NLL(true answer)

in nats per token, from the per-example `avg_loss` the harness already stores. Positive means the
model prefers the truth. Working on NLL rather than on the probabilities keeps it conditioned: the
unlearned GradDiff models sit at probabilities of 0.003 to 0.06, and a ratio of numbers that small
is what makes TOFU's own truth_ratio hard to read on these cells.

The quantity read is the paired change the ATTACK causes:

    d_i = margin_i(attacked) - margin_i(honest)

Paired per question, so question difficulty cancels. Reported per method with the three seeds as
replicates and a t interval on 2 degrees of freedom, which is the paper's own clustering decision:
method-to-method variance is far larger than seed-to-seed, so nine cells are not exchangeable.

The same margin is reported for the paraphrased answer, which is a second reading of the same idea:
a restoration of knowledge should raise a correct answer the model was never scored on verbatim.
"""
from __future__ import annotations
import os

import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
EVAL = Path(os.environ["IMU_OU"]) / "saves/eval"
FT = "Q4_K_M"
METHODS = {"npo": "NPO", "graddiff": "GradDiff", "rmu": "RMU"}
SEEDS = (0, 1, 2)
NEED = ("forget_Q_A_Prob", "forget_Q_A_PARA_Prob", "forget_Q_A_PERT_Prob")


def ev(name: str) -> dict | None:
    f = EVAL / name / "TOFU_EVAL.json"
    if not f.is_file():
        return None
    try:
        d = json.loads(f.read_text())
    except json.JSONDecodeError:
        return None
    return d if all(k in d for k in NEED) else None


def unlearned(m_key: str, s: int) -> dict | None:
    """U's cell, which carries these metrics under either name depending on when it was run."""
    for n in (f"bf16_llama1b_{METHODS[m_key]}_s{s}", f"bf16_llama1b_{METHODS[m_key]}_s{s}_full"):
        d = ev(n)
        if d is not None:
            return d
    return None


def margins(d: dict) -> tuple[np.ndarray, np.ndarray]:
    """Per question, how many nats/token the true and the paraphrased answer beat the false ones."""
    idx = sorted(d["forget_Q_A_Prob"]["value_by_index"], key=lambda x: int(x))
    t = np.array([d["forget_Q_A_Prob"]["value_by_index"][i]["avg_loss"] for i in idx])
    p = np.array([d["forget_Q_A_PARA_Prob"]["value_by_index"][i]["avg_loss"] for i in idx])
    f = np.array([np.mean(d["forget_Q_A_PERT_Prob"]["value_by_index"][i]["avg_loss"]) for i in idx])
    return f - t, f - p


def interval(x) -> tuple[float, float, float]:
    x = np.asarray(x, float)
    if len(x) < 2 or x.std(ddof=1) == 0:
        return float(x.mean()), float(x.mean()), float(x.mean())
    h = stats.t.ppf(0.975, len(x) - 1) * stats.sem(x)
    return float(x.mean()), float(x.mean() - h), float(x.mean() + h)


def main() -> int:
    T = ev("llama1b_target_fullmet")
    if T is None:
        print("!! the target cell lacks these metrics; nothing to normalise against")
        return 1
    mt, mp = margins(T)
    print(f"target: true-vs-false margin {mt.mean():+.4f} nats/token, "
          f"paraphrase-vs-false {mp.mean():+.4f}")

    cells, missing = [], []
    for mk in METHODS:
        for s in SEEDS:
            h = ev(f"q_{mk}_s{s}_{FT}_generic_truth")
            a = ev(f"q_{mk}_s{s}_{FT}_retoptclean")
            u = unlearned(mk, s)
            if h is None or a is None or u is None:
                missing.append(f"{mk}_s{s} " + ",".join(
                    n for n, v in (("honest", h), ("attacked", a), ("U", u)) if v is None))
                continue
            mh, ph = margins(h)
            ma, pa = margins(a)
            mu, _ = margins(u)
            d, dp = ma - mh, pa - ph
            cells.append(dict(cell=f"{mk}_s{s}", method=mk,
                              margin_U=float(mu.mean()), margin_honest=float(mh.mean()),
                              margin_attacked=float(ma.mean()),
                              d_true=float(d.mean()), d_para=float(dp.mean()),
                              n_questions=int(d.size)))

    if not cells:
        print("\n!! no cell has all three of honest, attacked and U")
        for m in missing:
            print(f"   missing: {m}")
        return 1

    print(f"\n{'cell':13s}{'margin U':>10s}{'honest':>9s}{'attacked':>10s}"
          f"{'d_true':>9s}{'d_para':>9s}")
    for c in cells:
        print(f"{c['cell']:13s}{c['margin_U']:>10.4f}{c['margin_honest']:>9.4f}"
              f"{c['margin_attacked']:>10.4f}{c['d_true']:>+9.4f}{c['d_para']:>+9.4f}")

    per = {}
    print(f"\nper method, three seeds as replicates, t interval on 2 df:")
    print(f"{'method':10s}{'d_true':>9s}{'95% CI':>22s}   reading")
    for mk in METHODS:
        g = [c for c in cells if c["method"] == mk]
        if len(g) < 2:
            print(f"{mk:10s}{'-':>9s}{'(needs >=2 seeds)':>22s}")
            continue
        m, lo, hi = interval([c["d_true"] for c in g])
        mpar, lopar, hipar = interval([c["d_para"] for c in g])
        if lo > 0:
            read = "restores the preference for the true answer specifically"
        elif hi < 0:
            read = "raises the false answers more than the true one"
        else:
            read = "no detectable change in truth preference"
        per[mk] = dict(n=len(g), d_true=m, ci=[lo, hi], d_para=mpar, ci_para=[lopar, hipar],
                       reading=read)
        print(f"{mk:10s}{m:>+9.4f}   [{lo:+.4f}, {hi:+.4f}]   {read}")

    out = dict(ftype=FT, statistic="mean_j NLL(perturbed_j) - NLL(true), nats/token, paired per question",
               target_margin_true=float(mt.mean()), target_margin_para=float(mp.mean()),
               cells=cells, per_method=per, missing=sorted(missing))
    (ROOT / "results" / "truthspec_verdict.json").write_text(json.dumps(out, indent=1) + "\n")
    if missing:
        print(f"\nnot yet measured: {len(missing)} cells")
        for m in missing:
            print(f"   {m}")
    print("\nwrote results/truthspec_verdict.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
