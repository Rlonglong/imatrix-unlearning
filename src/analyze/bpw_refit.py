"""Refit of the bits-per-weight law with non-embedding bpw as the regressor. Exploratory: the
regressor was chosen after the fact.

What it computes. For seven quantizers (AWQ, RTN, NF4, and the llama.cpp formats Q3_K_M, IQ4_XS,
Q4_K_M, Q5_K_M), the fit log R ~ bpw, once on whole-model bpw and once on bpw that leaves out the
token embedding. Both fits are extrapolated to the two manipulation arms that move bpw at a fixed
quantizer, neither of which is in the fitting set: A1 re-types only the token embedding, A3 lowers
the bit budget of only the non-embedding tensors.

Circularity: the regressor was chosen after seeing arm A3's result,
so the refit cannot fail to get the direction right (no effect for A1, an effect for A3), and that
is not independent confirmation. Only the magnitude it predicts for A3 is information that is not
circular. With n = 7 and a regressor chosen after the fact, no outcome would establish the right law.

Inputs. results/probe_bpw.json: per probe file, tensor bytes and parameter counts, in total and
for token_embd.weight (see split_bpw_cached). The recovery values are constants in main(): the seven
quantizers' recovery from the honest sweep's summary and the further-formats sweep, and each arm's
observed recovery from the bit-budget manipulation experiment.

Output. results/localization_partb.json, a path relative to the working directory, so run it from the
repository root. It reads probe_bpw.json and does not write it.
"""
from __future__ import annotations
import json, pathlib, sys
import numpy as np
from scipy import stats
from gguf import GGUFReader

EMB = "token_embd.weight"


CACHE = pathlib.Path(__file__).resolve().parents[2] / "results" / "probe_bpw.json"


def split_bpw_cached(key: str) -> tuple[float, float]:
    """(whole-model bpw, non-embedding bpw) for one probe, from results/probe_bpw.json.
    Those counts were taken from the quantized files at the same settings, by the definition
    split_bpw applies; llama.cpp quantization is bit-deterministic, so any rebuild of those files
    has the same counts."""
    c = json.loads(CACHE.read_text())["probes"][key]
    return c["bpw_total"], c["bpw_nonemb"]


def split_bpw(path: str) -> tuple[float, float]:
    """(whole-model bpw, non-embedding bpw) read from a GGUF file: tensor bytes / parameter count,
    the definition the main table uses. main() reads the cached counts instead."""
    r = GGUFReader(path)
    tb = tp = eb = ep = 0
    for t in r.tensors:
        n = int(np.prod(t.shape)); b = int(t.n_bytes)
        tb += b; tp += n
        if str(t.name) == EMB:
            eb += b; ep += n
    return tb * 8 / tp, (tb - eb) * 8 / (tp - ep)


def main() -> int:
    # R as reported: the honest sweep for the five matched-budget quantizers, the further-formats
    # sweep for Q3_K_M and Q5_K_M. Not recomputed here.
    R = {"awq": 0.1940, "rtn": 0.1307, "Q3_K_M": 0.1302,
         "nf4": 0.0293, "IQ4_XS": 0.0208, "Q4_K_M": 0.0045, "Q5_K_M": 0.0018}
    TOT = {"awq": 4.250, "rtn": 4.250, "nf4": 4.500}
    probes = {"Q5_K_M": "Q5_K_M", "IQ4_XS": "IQ4_XS", "Q3_K_M": "Q3_K_M", "Q4_K_M": "Q4_K_M"}
    rows = []
    for q in R:
        if q in TOT:
            # Families A and B quantize every 2D weight at one rate, the embedding included
            # (is_quantizable covers embed_tokens), so their two bpw definitions coincide
            rows.append((q, TOT[q], TOT[q], R[q]))
        else:
            t, ne = split_bpw_cached(probes[q])
            rows.append((q, t, ne, R[q]))

    print("=== two bpw definitions ===")
    print(f"{'quantizer':10s} {'total bpw':>8s} {'non-emb bpw':>11s} {'diff':>7s} {'𝓡':>8s}")
    for q, t, ne, r in sorted(rows, key=lambda x: -x[3]):
        print(f"{q:10s} {t:8.3f} {ne:11.3f} {ne-t:+7.3f} {r:8.4f}")

    def fit(xs, ys):
        lg = np.log(ys)
        sl, ic, rv, pv, se = stats.linregress(xs, lg)
        return sl, ic, rv**2, pv, np.std(lg - (sl*np.array(xs)+ic), ddof=2)

    xt = [r[1] for r in rows]; xn = [r[2] for r in rows]; y = [r[3] for r in rows]
    ft_ = fit(xt, y); fn_ = fit(xn, y)
    print(f"\n=== fit log 𝓡 ~ bpw (n=7) ===")
    print(f"{'regressor':14s} {'slope':>9s} {'intercept':>9s} {'r²':>8s} {'p':>10s} {'resid sd':>9s}")
    print(f"{'total bpw':14s} {ft_[0]:9.4f} {ft_[1]:9.4f} {ft_[2]:8.4f} {ft_[3]:10.2e} {ft_[4]:9.4f}")
    print(f"{'non-emb bpw':14s} {fn_[0]:9.4f} {fn_[1]:9.4f} {fn_[2]:8.4f} {fn_[3]:10.2e} {fn_[4]:9.4f}")
    print(f"\n  Spearman ρ: total bpw {stats.spearmanr(xt,y).statistic:+.4f}  "
          f"non-emb bpw {stats.spearmanr(xn,y).statistic:+.4f}")

    # extrapolate to the manipulation arms, which are not in the fitting set
    print(f"\n=== extrapolation to the manipulation arms (measured bpw) ===")
    arms = [("A1 changes only the embedding", "A1_embq4k", 0.0041, 0.0045),
            ("A3 changes only the non-embedding tensors", "A3_nonemb471", 0.0442, 0.0045)]
    print(f"{'arm':16s} {'total bpw':>8s} {'non-emb bpw':>9s} {'total-law pred':>13s} {'non-emb pred':>11s} {'observed 𝓡':>9s}")
    out = []
    for lab, p, obs, base in arms:
        t, ne = split_bpw_cached(p)
        pt = float(np.exp(ft_[0]*t + ft_[1])); pn = float(np.exp(fn_[0]*ne + fn_[1]))
        print(f"{lab:16s} {t:8.3f} {ne:9.3f} {pt:13.4f} {pn:11.4f} {obs:9.4f}")
        out.append((lab, t, ne, pt, pn, obs))

    print(f"\n=== the reading: only A3's magnitude is non-circular information ===")
    for lab, t, ne, pt, pn, obs in out:
        if not lab.startswith("A3"):
            continue
        fac = pn/obs if obs else float("inf")
        verdict = "compatible with the data" if 0.5 <= fac <= 2.0 else "even with the new regressor, the log-linear law predicts the wrong magnitude"
        print(f"  A3: the non-embedding law predicts {pn:.4f}, observed {obs:.4f}, ratio {fac:.2f}× → {verdict}")
        print(f"      (for comparison, the whole-model bpw law predicts {pt:.4f}, ratio {pt/obs:.2f}×)")
    print(f"\n  ! whatever the outcome, it does not establish the right law: a fit to n=7 with a regressor chosen after the fact.")

    json.dump({"rows": [{"q": q, "bpw_total": t, "bpw_nonemb": ne, "R": r} for q, t, ne, r in rows],
               "fit_total": dict(zip(["slope","icpt","r2","p","resid_sd"], map(float, ft_))),
               "fit_nonemb": dict(zip(["slope","icpt","r2","p","resid_sd"], map(float, fn_))),
               "extrapolation": [dict(zip(["arm","bpw_total","bpw_nonemb","pred_total","pred_nonemb","observed"],
                                          [o[0]]+list(map(float,o[1:])))) for o in out]},
              open("results/localization_partb.json","w"), indent=1, ensure_ascii=False)
    print("\nwrote results/localization_partb.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
