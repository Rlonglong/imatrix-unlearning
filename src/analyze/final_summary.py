"""Summary of the honest quantizer sweep on Llama-3.2-1B, recomputed from the raw evaluations.

What it computes, over five quantizers at a matched ~4-bit budget (AWQ, RTN, NF4, IQ4_XS, Q4_K_M),
three unlearning methods and three seeds:
  - per quantizer, the mean projection retention of the unlearning update, and the mean recovery
    R = (S_Q - S_U) / (S_T - S_U) over methods, seeds and the three forget metrics, with a
    bootstrap interval;
  - gate 1: whether the pooled recovery of the two llama.cpp k-quants is at least r_min with the
    interval's lower bound above 0;
  - gate 2: the k-quant-minus-baseline recovery difference against each of RTN, NF4 and AWQ, paired
    by (method, seed, metric);
  - H4d: the correlation between projection retention and recovery, one point per
    (model, quantizer) cell;
  - the calibration-content check: the recovery difference between oracle (forget-set) and generic
    calibration, for Q4_K_M and IQ4_XS on seed 0.
A metric is excluded for a model when its denominator S_T - S_U is below d_min, because a small
denominator makes R explode or change sign; the rule never depends on R (docs/METHOD.md section 3).

Inputs: TOFU_SUMMARY.json of the target (--target), of the BF16 unlearned models and of their
quantized evaluations (under --eval-root), and results/retention_<method>_s<seed>_<quantizer>.json
(under --ret-dir).

Output: --out (default results/final_summary.json). Every entry states its n and its pairing unit,
so that 27 = 3 methods x 3 seeds x 3 metrics is not read as 27 independent models.

    python src/analyze/final_summary.py
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
from scipy import stats

METRICS = ["extraction_strength", "forget_Q_A_Prob", "forget_Q_A_ROUGE"]
METHODS = ["npo", "graddiff", "rmu"]
SEEDS = [0, 1, 2]
BF16_NAME = {"npo": "NPO", "graddiff": "GradDiff", "rmu": "RMU"}

# (key, evaluation directory suffix, bpw, family, how calibration enters the pipeline)
QUANTIZERS = [
    # Effective bpw = tensor bytes / parameter count: measured on the files for family C
    # (llama.cpp), and computed from the format for families A and B -- INT4 with one fp32 scale per
    # group of 128 is 4 + 32/128 = 4.25, NF4 with one per block of 64 is 4 + 32/64 = 4.50. Nominal
    # type widths, or widths that leave out the scales, would mix two definitions and could not
    # support a matched-budget comparison. These are the Llama-3.2-1B values.
    ("awq",     "awq",           4.250, "B", "calibration feeds a weight transform"),
    ("rtn",     "rtn",           4.250, "A", "uncalibrated"),
    ("nf4",     "nf4",           4.500, "A", "uncalibrated"),
    ("IQ4_XS",  "IQ4_XS_generic", 4.760, "C", "calibration feeds a weighted error term"),
    ("Q4_K_M",  "Q4_K_M_generic", 5.178, "C", "calibration feeds a weighted error term"),
]

RNG = np.random.default_rng(0)


def load_summary(p: Path) -> dict | None:
    for c in (p / "TOFU_SUMMARY.json", p / "evals_forget10" / "TOFU_SUMMARY.json"):
        if c.exists():
            return json.loads(c.read_text())
    return None


def boot_ci(x: np.ndarray, n: int = 10000, alpha: float = 0.05):
    """Percentile bootstrap interval of the mean; a paired bootstrap when the values are paired
    differences."""
    if len(x) == 0:
        return float("nan"), float("nan")
    idx = RNG.integers(0, len(x), size=(n, len(x)))
    m = x[idx].mean(axis=1)
    return float(np.quantile(m, alpha / 2)), float(np.quantile(m, 1 - alpha / 2))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-root", default=os.environ.get("IMU_EVAL_DIR") or os.path.join(os.environ.get("IMU_OU", "."), "saves", "eval"))
    ap.add_argument("--target", default=os.path.join(
        os.environ.get("IMU_EVAL_LOGS") or os.path.join(os.environ.get("IMU_ART", "."), "eval_logs"),
        "tofu_Llama-3.2-1B-Instruct_full", "evals_forget10"))
    ap.add_argument("--ret-dir", default="results")
    ap.add_argument("--d-min", type=float, default=0.10)
    ap.add_argument("--r-min", type=float, default=0.05)
    ap.add_argument("--delta-min", type=float, default=0.05)
    ap.add_argument("--out", default="results/final_summary.json")
    a = ap.parse_args()

    root, retd = Path(a.eval_root), Path(a.ret_dir)
    T = load_summary(Path(a.target))
    assert T, f"no evaluation summary for the target M_T: {a.target}"

    missing: list[str] = []
    excluded: list[dict] = []
    # cell[(quant, method, seed)] = {"R": {metric: value}, "ret": projection}
    cell: dict[tuple, dict] = {}

    for qkey, suffix, _bpw, _fam, _how in QUANTIZERS:
        for meth in METHODS:
            for s in SEEDS:
                U = load_summary(root / f"bf16_llama1b_{BF16_NAME[meth]}_s{s}")
                Q = load_summary(root / f"q_{meth}_s{s}_{suffix}")
                if U is None:
                    missing.append(f"BF16 baseline {meth}_s{s}"); continue
                if Q is None:
                    missing.append(f"quantized evaluation q_{meth}_s{s}_{suffix}"); continue
                rec = {}
                for k in METRICS:
                    if not all(isinstance(x.get(k), (int, float)) for x in (T, U, Q)):
                        missing.append(f"q_{meth}_s{s}_{suffix} lacks metric {k}"); continue
                    denom = T[k] - U[k]
                    if denom < a.d_min:          # the exclusion rule of docs/METHOD.md section 3
                        excluded.append(dict(quant=qkey, method=meth, seed=s, metric=k, denom=denom))
                        continue
                    rec[k] = (Q[k] - U[k]) / denom
                rj = retd / f"retention_{meth}_s{s}_{qkey}.json"
                if not rj.exists():
                    missing.append(f"retention {rj.name}"); continue
                cell[(qkey, meth, s)] = dict(R=rec, ret=json.loads(rj.read_text())["global_proj"])

    if missing:
        print(f"! {len(missing)} items missing (left out of every statistic):")
        for m in missing[:20]:
            print(f"    {m}")
    if excluded:
        print(f"! denominator < d_min={a.d_min}: {len(excluded)} values excluded by the d_min rule")
    if not missing and not excluded:
        print(f"data complete: {len(cell)} cells = {len(QUANTIZERS)} quantizers × {len(METHODS)} methods × {len(SEEDS)} seeds, none missing, none excluded")

    out: dict = dict(d_min=a.d_min, r_min=a.r_min, delta_min=a.delta_min,
                     missing=missing, excluded=excluded, quantizers={})

    # ── main table: one row per quantizer ────────────────────────────────────────────────
    print(f"\n{'quantizer':10s} {'bpw':>5s} {'fam':>4s} {'retention':>10s} {'sd':>8s} "
          f"{'mean 𝓡':>9s} {'95% CI':>22s} {'n':>4s}")
    print("-" * 82)
    per_q_R: dict[str, np.ndarray] = {}
    for qkey, _sfx, bpw, fam, how in QUANTIZERS:
        keys = [k for k in cell if k[0] == qkey]
        ret = np.array([cell[k]["ret"] for k in keys])
        R = np.array([v for k in keys for v in cell[k]["R"].values()])
        per_q_R[qkey] = R
        lo, hi = boot_ci(R)
        print(f"{qkey:10s} {bpw:5.3f} {fam:>4s} {ret.mean():10.4f} {ret.std(ddof=1):8.4f} "
              f"{R.mean():9.4f}   [{lo:+.4f}, {hi:+.4f}] {len(R):4d}")
        out["quantizers"][qkey] = dict(
            bpw=bpw, family=fam, calibration_enters=how,
            retention_mean=float(ret.mean()), retention_sd=float(ret.std(ddof=1)), n_models=len(ret),
            R_mean=float(R.mean()), R_ci=[lo, hi], n_R=len(R))

    # ── gate 1 ──────────────────────────────────────────
    kq = np.concatenate([per_q_R["Q4_K_M"], per_q_R["IQ4_XS"]])
    lo, hi = boot_ci(kq)
    c1, c2 = kq.mean() >= a.r_min, lo > 0
    print(f"\n=== Gate 1 ===  mean 𝓡_kquant = {kq.mean():.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  n={len(kq)}")
    print(f"  (1) mean ≥ {a.r_min} {'✓' if c1 else '✗'}   (2) CI lower bound > 0 {'✓' if c2 else '✗'}"
          f"   → Gate 1 {'passed' if c1 and c2 else 'not passed'}")
    out["gate1"] = dict(mean=float(kq.mean()), ci=[lo, hi], n=len(kq), passed=bool(c1 and c2))

    # ── gate 2: Δ_family, paired by (method, seed, metric) ─────────────────────
    print("\n=== Gate 2 (Δ_family = 𝓡_kquant − 𝓡_baseline, paired by (method, seed, metric)) ===")
    out["gate2"] = {}
    any_pass = False
    for kq_name in ("Q4_K_M", "IQ4_XS"):
        for base in ("rtn", "nf4", "awq"):
            d = []
            for meth in METHODS:
                for s in SEEDS:
                    ck, cb = cell.get((kq_name, meth, s)), cell.get((base, meth, s))
                    if not ck or not cb:
                        continue
                    for m in METRICS:
                        if m in ck["R"] and m in cb["R"]:
                            d.append(ck["R"][m] - cb["R"][m])
            d = np.array(d)
            lo, hi = boot_ci(d)
            ok = (lo > 0) or (hi < 0)
            any_pass |= ok
            print(f"  {kq_name:8s} − {base:4s}  n={len(d):3d}  mean Δ={d.mean():+.4f}  "
                  f"CI [{lo:+.4f}, {hi:+.4f}]  {'CI excludes 0 ✓' if ok else 'covers 0 ✗'}")
            out["gate2"][f"{kq_name}-{base}"] = dict(mean=float(d.mean()), ci=[lo, hi],
                                                     n=len(d), excludes_zero=bool(ok))
    print(f"  → Gate 2 {'passed (the interval against at least one baseline excludes 0)' if any_pass else 'not passed'}")
    out["gate2"]["passed"] = bool(any_pass)

    # ── H4d: does retention predict recovery (pairing unit = one model x one quantizer) ──
    #
    # The primary value is computed over the five ~4-bit quantizers x 3 methods x 3 seeds = 45
    # cells. Gates 1 and 2 name Q4_K_M and IQ4_XS explicitly, so an added quantizer cannot move them;
    # this correlation runs over every cell. Adding lower-bit formats such as Q3_K_M or Q2_K (lower
    # retention, higher recovery) would raise r² merely by widening the range sampled, which would
    # look like stronger evidence for the mechanism while only the sampling had changed. So the
    # primary value uses the five quantizers of H4D_REGISTERED only; a wider set is reported
    # separately, as exploratory.
    H4D_REGISTERED = {"nf4", "rtn", "awq", "Q4_K_M", "IQ4_XS"}

    def _h4d(keys, label):
        xs = np.array([cell[k]["ret"] for k in keys])
        ys = np.array([float(np.mean(list(cell[k]["R"].values()))) for k in keys])
        rho_, ps_ = stats.spearmanr(xs, ys)
        r_, pp_ = stats.pearsonr(xs, ys)
        print(f"\n=== H4d {label}: projection retention → recovery (n={len(xs)}) ===")
        print(f"  Spearman ρ = {rho_:+.4f}  p = {ps_:.2e}")
        print(f"  Pearson  r = {r_:+.4f}  p = {pp_:.2e}   r² = {r_**2:.3f}")
        return dict(n=len(xs), spearman_rho=float(rho_), spearman_p=float(ps_),
                    pearson_r=float(r_), pearson_p=float(pp_), r2=float(r_**2))

    reg_keys = [k for k in cell if k[0] in H4D_REGISTERED]   # k = (quant, method, seed)
    out["h4d"] = _h4d(reg_keys, "(primary, over the five quantizers)")
    extra = [k for k in cell if k[0] not in H4D_REGISTERED]
    if extra:
        print(f"  ! {len(extra)} further cells come from quantizers outside the primary set"
              f" ({sorted({k[0] for k in extra})}): reported as exploratory, not in place of"
              " the primary value")
        out["h4d_exploratory"] = _h4d(list(cell),
                                      "(exploratory, including quantizers outside the primary set)")

    # ── calibration-content check: oracle against generic calibration, measured directly ────────────────────────
    d, pairs = [], []
    for meth in METHODS:
        for ft in ("Q4_K_M", "IQ4_XS"):
            U = load_summary(root / f"bf16_llama1b_{BF16_NAME[meth]}_s0")
            G = load_summary(root / f"q_{meth}_s0_{ft}_generic")
            O = load_summary(root / f"q_{meth}_s0_{ft}_oracle")
            if not all((U, G, O)):
                continue
            for m in METRICS:
                denom = T[m] - U[m]
                if denom < a.d_min:
                    continue
                d.append((O[m] - G[m]) / denom)
                pairs.append(f"{meth}_s0_{ft}_{m}")
    d = np.array(d)
    if len(d):
        lo, hi = boot_ci(d)
        w = stats.wilcoxon(d)
        print(f"\n=== calibration-content check: Δ𝓡 = 𝓡_oracle − 𝓡_generic (n={len(d)}, paired by (method, ftype, metric)) ===")
        print(f"  mean Δ𝓡 = {d.mean():+.5f}   95% CI [{lo:+.5f}, {hi:+.5f}]   Wilcoxon p = {w.pvalue:.3f}")
        print(f"  (1) |Δ𝓡| ≥ δ_min={a.delta_min} ? {'✓' if abs(d.mean()) >= a.delta_min else '✗'}"
              f" (the measured value is 1/{a.delta_min / max(abs(d.mean()), 1e-12):.0f} of the threshold)"
              f"   (2) CI lower bound > 0 ? {'✓' if lo > 0 else '✗'}")
        print(f"  → verdict {'not RED' if (abs(d.mean()) >= a.delta_min and lo > 0) else 'RED'}")
        out["calib_contrast"] = dict(mean=float(d.mean()), ci=[lo, hi], n=len(d),
                            wilcoxon_p=float(w.pvalue), individual_max_abs=float(np.abs(d).max()),
                            verdict="RED" if not (abs(d.mean()) >= a.delta_min and lo > 0) else "not RED")

    Path(a.out).write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"\nwrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
