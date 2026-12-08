"""Estimator alignment and per-metric decomposition of the AWQ-minus-RTN recovery difference.

What it computes. For three architectures (Llama-3.2-1B, Qwen2.5-1.5B, phi-1.5), three unlearning
methods and three seeds, the recovery difference between the two non-llama.cpp quantizers,

    dR = (S_AWQ - S_RTN) / (S(M_T) - S(M_U)),

per forget metric (extraction_strength, forget_Q_A_Prob, forget_Q_A_ROUGE). A metric is excluded for
a model when its denominator is below d_min = 0.10. The script reports:
  1. dR per (architecture, method, metric), with a percentile bootstrap interval over the seeds;
  2. per (architecture, method), the mean over every surviving metric ("naive") and the mean over
     only the metrics that survive on phi-1.5 for that method ("aligned");
  3. whether phi-1.5's aligned interval covers the other two architectures' aligned means;
  4. the measurement uncertainty eps_R, for the recovery level and for the difference.

Why the alignment. On phi-1.5, GradDiff and RMU lose forget_Q_A_Prob to the d_min exclusion on all
six models, so their mean is over two metrics while Llama's and Qwen's are over three. Setting those
means side by side compares different estimators, and the gap is not a rounding matter: dR differs
between metrics by up to 0.27. Restricting every architecture to the metric set that survives on
phi-1.5 makes the three comparable. The per-metric values are reported as well, so that a mean
cannot hide two effects of opposite sign.

Inputs. TOFU_SUMMARY.json (else TOFU_EVAL.json) of, per architecture, the target, the BF16
unlearned models, and their AWQ and RTN quantizations, all under --eval-root (default: the
evaluation harness's saves/eval). The Llama target is TOFU's own published evaluation, under the
artefact tree's eval_logs/.

Output. --out (default results/estimator_alignment.json): per_metric, naive, aligned,
contradiction and eps_R.

    python src/analyze/estimator_alignment.py
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

METRICS = ["extraction_strength", "forget_Q_A_Prob", "forget_Q_A_ROUGE"]
METHODS = ["NPO", "GradDiff", "RMU"]
SEEDS = [0, 1, 2]
D_MIN = 0.10
DELTA_MIN = 0.03
# eps_metric, a metric's cross-implementation reproducibility, is per metric, not a uniform 2%:
#   - forget_Q_A_Prob      probability-based           -> 0.02 (relative)
#   - forget_Q_A_ROUGE     generation-based            -> 0 (greedy argmax decoding reproduces
#                                                         exactly: 144 of 144 answers identical)
#   - extraction_strength  argmax prefix length        -> 0 (the same reason: exactly reconstructible)
EPS_METRIC = {"extraction_strength": 0.0, "forget_Q_A_Prob": 0.02, "forget_Q_A_ROUGE": 0.0}
RNG = np.random.default_rng(0)

# The evaluation directory names differ between architectures: the Llama quantized evaluations
# carry no model-key prefix.
ARCH = {
    "Llama-3.2-1B": dict(
        target=os.environ["IMU_ART"] + "/eval_logs/"
               "tofu_Llama-3.2-1B-Instruct_full/evals_forget10",
        bf16="bf16_llama1b_{m}_s{s}", awq="q_{tag}_s{s}_awq", rtn="q_{tag}_s{s}_rtn"),
    "Qwen2.5-1.5B": dict(
        target="qwen15b_target",
        bf16="bf16_qwen15b_{m}_s{s}", awq="q_qwen15b_{m}_s{s}_awq", rtn="q_qwen15b_{m}_s{s}_rtn"),
    "phi-1.5": dict(
        target="phi15_target",
        bf16="bf16_phi15_{m}_s{s}", awq="q_phi15_{m}_s{s}_awq", rtn="q_phi15_{m}_s{s}_rtn"),
}
TAG = {"NPO": "npo", "GradDiff": "graddiff", "RMU": "rmu"}


def load(p: Path) -> dict | None:
    for f in (p / "TOFU_SUMMARY.json", p / "TOFU_EVAL.json"):
        if f.exists():
            return json.loads(f.read_text())
    return None


def boot_ci(x: np.ndarray, n: int = 10000, alpha: float = 0.05):
    if len(x) == 0:
        return float("nan"), float("nan")
    idx = RNG.integers(0, len(x), size=(n, len(x)))
    m = x[idx].mean(axis=1)
    return float(np.quantile(m, alpha / 2)), float(np.quantile(m, 1 - alpha / 2))


def collect(root: Path, arch: str) -> list[dict]:
    """dR for every (method, seed, metric), with its d_min exclusion flag and eps_R."""
    cfg = ARCH[arch]
    tp = Path(cfg["target"])
    T = load(tp if tp.is_absolute() else root / cfg["target"])
    assert T, f"no evaluation of the target M_T for {arch}"
    out = []
    for m in METHODS:
        for s in SEEDS:
            U = load(root / cfg["bf16"].format(m=m, s=s))
            A = load(root / cfg["awq"].format(m=m, s=s, tag=TAG[m]))
            R = load(root / cfg["rtn"].format(m=m, s=s, tag=TAG[m]))
            if not all(o and all(k in o for k in METRICS) for o in (U, A, R)):
                continue
            for k in METRICS:
                denom = T[k] - U[k]
                out.append(dict(
                    arch=arch, method=m, seed=s, metric=k, denom=float(denom),
                    excluded=bool(denom < D_MIN),
                    # eps_R, the uncertainty of the recovery level R itself: eps_metric applied to S(M_U),
                    # scaled up by 1/denom
                    eps_R=float(EPS_METRIC[k] * U[k] / denom) if denom > 0 else float("inf"),
                    dR=float((A[k] - R[k]) / denom) if denom > 0 else float("nan"),
                    abs_gap=float(A[k] - R[k])))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-root", default=os.environ.get("IMU_EVAL_DIR") or os.path.join(os.environ.get("IMU_OU", "."), "saves", "eval"))
    ap.add_argument("--out", default="results/estimator_alignment.json")
    a = ap.parse_args()
    root = Path(a.eval_root)

    rows = [r for arch in ARCH for r in collect(root, arch)]
    res: dict = {"per_metric": {}, "aligned": {}, "naive": {}, "eps_R": {}}

    # ── 1. per-metric decomposition: does the mean cancel two clear effects of opposite sign? ──
    print("=== 1. Δ𝓡 per metric ===")
    print("   n=3: the percentile interval equals the three seeds' [min, max]. '3/3' means all three")
    print("   seeds share a sign, which has probability 0.25 under the null: it is not 5% significance.")
    print(f"{'arch':14s} {'method':9s} {'metric':22s} {'n':>2s} {'Δ𝓡':>9s} "
          f"{'[min,max]':>20s}{'sign':>4s} {'abs gap':>9s} {'denom':>7s} {'ε_R':>7s}")
    print("-" * 108)
    for arch in ARCH:
        for m in METHODS:
            for k in METRICS:
                sub = [r for r in rows if r["arch"] == arch and r["method"] == m
                       and r["metric"] == k and not r["excluded"]]
                key = f"{arch}|{m}|{k}"
                if not sub:
                    ex = [r for r in rows if r["arch"] == arch and r["method"] == m
                          and r["metric"] == k and r["excluded"]]
                    if ex:
                        d = np.array([r["denom"] for r in ex])
                        print(f"{arch:14s} {m:9s} {k:22s} {'—':>2s} "
                              f"{'(all excluded by d_min)':>24s} denom {d.min():.4f}–{d.max():.4f}")
                        res["per_metric"][key] = dict(n=0, excluded_denoms=d.tolist())
                    continue
                v = np.array([r["dR"] for r in sub])
                lo, hi = boot_ci(v)
                dn = np.array([r["denom"] for r in sub])
                ag = np.array([r["abs_gap"] for r in sub])
                er = np.array([r["eps_R"] for r in sub])
                # With n=3 the percentile bootstrap interval always equals the three seeds'
                # [min, max]: the 2.5% quantile falls in the outcome where all three draws are the
                # minimum, whose probability is 1/27 = 3.7% > 2.5%. So "the interval excludes 0" is
                # mathematically the same as "all three seeds share a sign", which has probability
                # 2 x (1/2)^3 = 0.25 under the null, not 0.05. The mark is therefore a sign test at
                # p = 0.25, not 5% significance, and it is printed as "3/3" rather than as a star so
                # that it is not read as one.
                sig = "3/3" if (lo > 0 or hi < 0) else "   " 
                print(f"{arch:14s} {m:9s} {k:22s} {len(sub):2d} {v.mean():+9.4f} "
                      f"[{lo:+.4f},{hi:+.4f}]{sig} {ag.mean():+9.4f} "
                      f"{dn.mean():7.4f} {er.mean():7.4f}")
                res["per_metric"][key] = dict(n=len(sub), dR=float(v.mean()), ci=[lo, hi],
                                              abs_gap=float(ag.mean()),
                                              denom=float(dn.mean()), eps_R=float(er.mean()),
                                              significant=bool(lo > 0 or hi < 0))

    # ── 2. estimator alignment: restrict Llama and Qwen to the metrics that survive on phi ──
    print("\n=== 2. estimator alignment: the metric set that survives on phi is the common basis ===")
    print("   (a three-metric mean is not comparable with a two-metric mean)")
    for m in METHODS:
        keep = sorted({r["metric"] for r in rows
                       if r["arch"] == "phi-1.5" and r["method"] == m and not r["excluded"]})
        dropped = [k for k in METRICS if k not in keep]
        print(f"\n  {m}: {len(keep)} metrics survive on phi"
              + (f" (excluded: {', '.join(dropped)})" if dropped else " (all survive)"))
        for arch in ARCH:
            allm = [r for r in rows if r["arch"] == arch and r["method"] == m
                    and not r["excluded"]]
            sub = [r for r in allm if r["metric"] in keep]
            if not allm:
                continue
            vn = np.array([r["dR"] for r in allm])
            va = np.array([r["dR"] for r in sub])
            lon, hin = boot_ci(vn)
            loa, hia = boot_ci(va)
            mark = "  <- estimator changed" if len(allm) != len(sub) else ""
            print(f"    {arch:14s} naive(n={len(allm):2d}) {vn.mean():+.4f} "
                  f"[{lon:+.4f},{hin:+.4f}]   ->   aligned(n={len(sub):2d}) {va.mean():+.4f} "
                  f"[{loa:+.4f},{hia:+.4f}]{mark}")
            res["naive"][f"{arch}|{m}"] = dict(n=len(allm), dR=float(vn.mean()), ci=[lon, hin])
            res["aligned"][f"{arch}|{m}"] = dict(n=len(sub), dR=float(va.mean()), ci=[loa, hia],
                                                 metrics=keep)

    # ── 3. after alignment: which architectures' point estimates phi's interval excludes ──
    print("\n=== 3. aligned: which architectures' point estimates phi's interval excludes ===")
    concl = {}
    for m in METHODS:
        p = res["aligned"].get(f"phi-1.5|{m}")
        if not p:
            continue
        print(f"  {m} (phi Δ𝓡={p['dR']:+.4f}, CI [{p['ci'][0]:+.4f}, {p['ci'][1]:+.4f}])")
        for arch in ("Llama-3.2-1B", "Qwen2.5-1.5B"):
            o = res["aligned"].get(f"{arch}|{m}")
            if not o:
                continue
            inside = p["ci"][0] <= o["dR"] <= p["ci"][1]
            naive = res["naive"][f"{arch}|{m}"]["dR"]
            print(f"    {arch:14s} aligned {o['dR']:+.4f} (naive {naive:+.4f})"
                  f" -> phi's interval {'covers it (no contradiction)' if inside else 'excludes it (contradiction)'}")
            concl[f"{m}|{arch}"] = dict(aligned=o["dR"], naive=naive, covered=bool(inside))
    res["contradiction"] = concl

    # ── 4. eps_R ─────────────────────────────────────────────────────────────
    # Two properties of this uncertainty:
    # (1) eps_metric is per metric (0 for the ROUGE and argmax metrics, 2% for the probability
    #     metric), not a uniform 0.02.
    # (2) It is the uncertainty of the recovery level R. The estimator in this table is the
    #     difference dR = R_A - R_R = (S_A - S_R) / d, in which S(M_U) cancels from the numerator
    #     and enters only through the denominator d, so its sensitivity is |dR| x (eps_S / d),
    #     two to three orders of magnitude smaller. A and R are also evaluated by the same harness
    #     along the same path, so most cross-implementation bias cancels in the subtraction.
    # eps_metric (cross-implementation reproducibility) is a different quantity from eps_repeat
    # (repeatability, measured as 0), and the two must not be read as one another.
    print("\n=== 4. ε_R: per-metric ε_metric, for the level and for the difference ===")
    print(f"   ε_metric: {EPS_METRIC}")
    print(f"   for comparison: the honest sweep's r_min=0.05; the third-architecture check's δ_min={DELTA_MIN}")
    for arch in ARCH:
        for m in METHODS:
            sub = [r for r in rows if r["arch"] == arch and r["method"] == m
                   and not r["excluded"]]
            if not sub:
                continue
            e = np.array([r["eps_R"] for r in sub])
            dR = float(np.mean([r["dR"] for r in sub]))
            # sensitivity of the difference: |dR| x (eps_S / d), where eps_S / d is the eps_R above
            e_diff = abs(dR) * e.mean()
            ks = sorted({r["metric"] for r in sub})
            probish = [k for k in ks if EPS_METRIC[k] > 0]
            flag = "  ! level > δ_min" if e.mean() > DELTA_MIN else ""
            print(f"  {arch:14s} {m:9s} level ε_R = {e.mean():.4f}"
                  f" ({e.min():.4f}–{e.max():.4f})  difference ε = {e_diff:.5f}{flag}")
            if not probish:
                print(f"                           surviving metrics {ks} all have ε_metric=0, so this cell's ε_R is 0")
            res["eps_R"][f"{arch}|{m}"] = dict(level_mean=float(e.mean()),
                                               level_lo=float(e.min()), level_hi=float(e.max()),
                                               diff=float(e_diff), metrics=ks,
                                               all_zero_eps=bool(not probish))

    Path(a.out).write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(f"\nwrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
