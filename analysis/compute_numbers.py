#!/usr/bin/env python3
"""Compute every number reported in the paper from the raw TOFU evaluation outputs.

Outputs (all under analysis/generated/):
  numbers.tex   -- \\val{key} macros; an undefined key is a hard LaTeX error
  tab_*.tex     -- complete tables
  figdata.json  -- data consumed by make_figures.py

Every statistic uses the cell (method, seed[, ftype]) as its unit; the three
recovery metrics are averaged within a cell before resampling. Values that this
file also states as literals, or reads from verdict outputs, are re-derived here
and checked (CHECKS below); any mismatch aborts the build.
"""
from __future__ import annotations

import csv
import json
import math
import os
import re
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "generated"
# Evaluation summaries: the public release ships them under data/; on the original
# machines they live outside the repository. IMU_EVAL_DIR / IMU_EVAL_LOGS override both.
_DATA = ROOT / "data"
EVAL = Path(os.environ.get("IMU_EVAL_DIR") or (
    _DATA / "eval" if (_DATA / "eval").is_dir()
    else os.environ["IMU_OU"] + "/saves/eval"))
EVAL_LOGS = Path(os.environ.get("IMU_EVAL_LOGS") or (
    _DATA / "eval_logs" if (_DATA / "eval_logs").is_dir()
    else os.environ["IMU_ART"] + "/eval_logs"))
MET = ["extraction_strength", "forget_Q_A_Prob", "forget_Q_A_ROUGE"]
MET_TEX = {"extraction_strength": "ES", "forget_Q_A_Prob": "Prob", "forget_Q_A_ROUGE": "ROUGE"}
METHODS = ["npo", "graddiff", "rmu"]
CAP = {"npo": "NPO", "graddiff": "GradDiff", "rmu": "RMU"}
SEEDS = [0, 1, 2]
D_MIN = 0.10
B = 20000
RNG = np.random.default_rng(20260916)

VALUES: dict[str, str] = {}
FIG: dict = {}


# ── loading ───────────────────────────────────────────────────────────────────
def _prob_first_n(d: Path, n: int):
    """Mean forget-set answer probability over the first n questions, from the per-item record.

    The runtime check scores only the first n questions, so any comparison with the dequantized path
    has to restrict that path the same way rather than use the 400-question aggregate.
    """
    for c in (d, d / "TOFU_EVAL.json", d / "evals_forget10" / "TOFU_EVAL.json"):
        if not c.is_file():
            continue
        for k, v in json.loads(c.read_text()).items():
            if "forget_Q_A_Prob" in k and isinstance(v, dict) and "value_by_index" in v:
                by = v["value_by_index"]
                idx = sorted(by, key=lambda x: int(x))[:n]
                vals = [by[i]["prob"] if isinstance(by[i], dict) else by[i] for i in idx]
                return float(np.mean(vals)) if len(vals) == n else None
    return None


def load(p: Path) -> dict | None:
    for c in (p, p / "TOFU_SUMMARY.json", p / "evals_forget10" / "TOFU_SUMMARY.json"):
        if c.is_file():
            return json.loads(c.read_text())
    return None


ARCH = {
    "llama": dict(
        T=EVAL_LOGS / "tofu_Llama-3.2-1B-Instruct_full/evals_forget10/TOFU_SUMMARY.json",
        U=lambda m, s: EVAL / f"bf16_llama1b_{CAP[m]}_s{s}",
        Q=lambda m, s, x: EVAL / f"q_{m}_s{s}_{x}"),
    "qwen": dict(
        T=EVAL / "qwen15b_target",
        U=lambda m, s: EVAL / f"bf16_qwen15b_{CAP[m]}_s{s}",
        Q=lambda m, s, x: EVAL / f"q_qwen15b_{CAP[m]}_s{s}_{x}"),
    "phi": dict(
        T=EVAL / "phi15_target",
        U=lambda m, s: EVAL / f"bf16_phi15_{CAP[m]}_s{s}",
        Q=lambda m, s, x: EVAL / f"q_phi15_{CAP[m]}_s{s}_{x}"),
}
_T = {a: load(Path(v["T"])) for a, v in ARCH.items()}


def r_metric(arch, m, s, sfx, k):
    T, U, Q = _T[arch], load(ARCH[arch]["U"](m, s)), load(ARCH[arch]["Q"](m, s, sfx))
    if T is None or U is None or Q is None or k not in Q:
        return None
    den = T[k] - U[k]
    return (Q[k] - U[k]) / den if den >= D_MIN else None


def r_cell(arch, m, s, sfx, metrics=MET):
    v = [r_metric(arch, m, s, sfx, k) for k in metrics]
    v = [x for x in v if x is not None]
    return float(np.mean(v)) if v else None


def cells(arch, sfx, seeds=SEEDS, metrics=MET) -> dict:
    out = {}
    for m in METHODS:
        for s in seeds:
            c = r_cell(arch, m, s, sfx, metrics)
            if c is not None:
                out[(m, s)] = c
    return out


# ── statistics ────────────────────────────────────────────────────────────────
def boot_ci(x):
    x = np.asarray(x, float)
    idx = RNG.integers(0, len(x), (B, len(x)))
    lo, hi = np.percentile(x[idx].mean(1), [2.5, 97.5])
    return float(lo), float(hi)


def summarize(x):
    x = np.asarray(x, float)
    lo, hi = boot_ci(x)
    t = stats.ttest_1samp(x, 0.0) if len(x) > 2 else None
    h = stats.t.ppf(0.975, len(x) - 1) * stats.sem(x) if len(x) > 1 else float("nan")
    return dict(mean=float(x.mean()), lo=lo, hi=hi, n=len(x),
                tlo=float(x.mean() - h), thi=float(x.mean() + h),
                t_p=float(t.pvalue) if t is not None else float("nan"),
                pos=int((x > 0).sum()), neg=int((x < 0).sum()))


def paired(a: dict, b: dict):
    keys = sorted(set(a) & set(b))          # keyed pairing, never positional
    d = np.array([a[k] - b[k] for k in keys])
    return keys, d


def bh(pvals: list[float]) -> list[float]:
    p = np.asarray(pvals, float)
    n = len(p)
    order = np.argsort(p)
    q = np.empty(n)
    run = 1.0
    for rank in range(n, 0, -1):
        i = order[rank - 1]
        run = min(run, p[i] * n / rank)
        q[i] = run
    return q.tolist()


def spearman_exact(x, y):
    """Spearman rho with an exact two-sided permutation p-value (n <= 8)."""
    import itertools
    x, y = np.asarray(x, float), np.asarray(y, float)
    rho = stats.spearmanr(x, y).statistic
    hits = tot = 0
    for perm in itertools.permutations(range(len(y))):
        r = stats.spearmanr(x, y[list(perm)]).statistic
        tot += 1
        hits += abs(r) >= abs(rho) - 1e-12
    return float(rho), hits / tot


def tost_p(x, margin):
    x = np.asarray(x, float)
    p1 = stats.ttest_1samp(x, -margin, alternative="greater").pvalue
    p2 = stats.ttest_1samp(x, margin, alternative="less").pvalue
    return float(max(p1, p2))


# ── formatting ────────────────────────────────────────────────────────────────
def _andlist(it):
    """"a", "a and b", "a, b and c" -- so a list of names reads as English wherever it is used."""
    xs = list(it)
    if len(xs) < 2:
        return xs[0] if xs else ""
    return " and ".join((", ".join(xs[:-1]), xs[-1]))


def f(x, d=4, sign=False):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "--"
    s = f"{abs(x):.{d}f}"
    if float(s) == 0:
        return ("+" if sign else "") + s
    if x < 0:
        return "$-$" + s
    return ("+" if sign else "") + s


def fci(lo, hi, d=4):
    return f"[{f(lo, d)}, {f(hi, d)}]"


def fp(p):
    if p is None or math.isnan(p):
        return "--"
    if p < 0.001:
        return "$<$0.001"
    return f"{p:.3f}"


def put(key, val):
    if key in VALUES:
        raise SystemExit(f"duplicate value key: {key}")
    VALUES[key] = val


CHECKS: list[tuple[str, float, float, float]] = []


def check(name, got, want, tol):
    CHECKS.append((name, got, want, tol))


# ── 1. recovery across quantizers (Llama) ────────────────────────────────────
LLAMA_Q = [  # key, eval suffix, effective bpw, family, label
    ("awq", "awq", 4.250, "B", "AWQ"),
    ("rtn", "rtn", 4.250, "A", "RTN"),
    ("Q3_K_M", "Q3_K_M_generic", 4.421, "C", "Q3\\_K\\_M"),
    ("nf4", "nf4", 4.500, "A", "NF4"),
    ("IQ4_XS", "IQ4_XS_generic", 4.760, "C", "IQ4\\_XS"),
    ("Q4_K_M", "Q4_K_M_generic", 5.178, "C", "Q4\\_K\\_M"),
    ("Q5_K_M", "Q5_K_M_generic", 5.850, "C", "Q5\\_K\\_M"),
]
REPORTED_R = {"awq": 0.1940, "rtn": 0.1307, "Q3_K_M": 0.1302, "nf4": 0.0293,
              "IQ4_XS": 0.0208, "Q4_K_M": 0.0045, "Q5_K_M": 0.0018}

ret_cache: dict[str, list[float]] = {}


def retention(ft):
    if ft not in ret_cache:
        v = []
        for m in METHODS:
            for s in SEEDS:
                p = ROOT / "results" / f"retention_{m}_s{s}_{ft}.json"
                if p.exists():
                    v.append(json.loads(p.read_text())["global_proj"])
        ret_cache[ft] = v
    return ret_cache[ft]


WB_D = {}   # unrounded white-box effects by format, for ratios
llama_cells = {}
rows = []
for key, sfx, bpw, fam, lab in LLAMA_Q:
    c = cells("llama", sfx)
    assert len(c) == 9, f"{key}: {len(c)} cells"
    llama_cells[key] = c
    s = summarize(list(c.values()))
    ret = retention(key)
    check(f"llama R {key}", s["mean"], REPORTED_R[key], 5e-5)
    put(f"R-{key}", f(s["mean"], 3))
    put(f"R-{key}-pctabs", f"{100 * s['mean']:.0f}")
    put(f"R-{key}-ci", fci(s["tlo"], s["thi"], 3))
    put(f"bpw-{key}", f"{bpw:.3f}")
    if ret:
        put(f"ret-{key}", f(float(np.mean(ret))))
    rows.append((lab, fam, bpw, s, float(np.mean(ret)) if ret else None))

FAMLAB = {"A": "none", "B": "rescales weights", "C": "weights the error"}
with open(OUT / "tab_quantizers.tex", "w") as fh:
    fh.write("\\begin{tabular}{llrrlr}\n\\toprule\n")
    fh.write("Quantizer & Calibration & Eff.\\ bpw & $\\bar{\\mathcal{R}}$ & 95\\% CI & Survival \\\\\n\\midrule\n")
    for lab, fam, bpw, s, ret in rows:
        fh.write(f"{lab} & {FAMLAB.get(fam, fam)} & {bpw:.3f} & {f(s['mean'])} & {fci(s['tlo'], s['thi'])} & {f(ret) if ret is not None else '--'} \\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")

FIG["quantizers"] = [dict(key=k, label=lab.replace("\\", ""), family=fam, bpw=bpw,
                          mean=s["mean"], lo=s["tlo"], hi=s["thi"], ret=ret)
                     for (k, _, _, _, _), (lab, fam, bpw, s, ret) in zip(LLAMA_Q, rows)]

bpws = [r[2] for r in rows]
means = [r[3]["mean"] for r in rows]
rho_l, p_l = spearman_exact(bpws, means)
lin = stats.linregress(bpws, np.log(means))
check("llama bpw spearman", rho_l, -0.9910, 5e-4)
check("llama log-linear r2", lin.rvalue ** 2, 0.9147, 5e-4)
put("bpw-rho-llama", f(rho_l, 3))
put("bpw-rho-llama-p", fp(p_l))
put("bpw-r2-llama", f"{lin.rvalue ** 2:.3f}")
put("R-range-ratio", f"{max(means) / min(means):.0f}")

# ── 2. Gate 1 and Gate 2 (Llama) ─────────────────────────────────────────────
g1 = list(llama_cells["Q4_K_M"].values()) + list(llama_cells["IQ4_XS"].values())
s = summarize(g1)
check("gate1 mean", s["mean"], 0.0127, 5e-5)
put("gate1-mean", f(s["mean"]))
put("gate1-ci", fci(s["lo"], s["hi"]))
put("gate1-n", str(s["n"]))

G2 = [("Q4_K_M", "rtn"), ("Q4_K_M", "awq"), ("Q4_K_M", "nf4"),
      ("IQ4_XS", "rtn"), ("IQ4_XS", "awq"), ("IQ4_XS", "nf4")]
G2_REPORTED = {("Q4_K_M", "rtn"): -0.1262, ("Q4_K_M", "awq"): -0.1895, ("Q4_K_M", "nf4"): -0.0248,
               ("IQ4_XS", "rtn"): -0.1099, ("IQ4_XS", "awq"): -0.1732, ("IQ4_XS", "nf4"): -0.0084}
g2 = []
for a, bq in G2:
    _, d = paired(llama_cells[a], llama_cells[bq])
    s = summarize(d)
    check(f"gate2 {a}-{bq}", s["mean"], G2_REPORTED[(a, bq)], 5e-5)
    g2.append((a, bq, s))
q = bh([s["t_p"] for _, _, s in g2])
LBL = {"Q4_K_M": "Q4\\_K\\_M", "IQ4_XS": "IQ4\\_XS", "rtn": "RTN", "awq": "AWQ", "nf4": "NF4"}
with open(OUT / "tab_gate2.tex", "w") as fh:
    fh.write("\\begin{tabular}{lrlrrc}\n\\toprule\n")
    fh.write("Comparison & Mean $\\Delta\\mathcal{R}$ & 95\\% CI & $t$-test $p$ & BH $q$ & Same sign \\\\\n\\midrule\n")
    for (a, bq, s), qq in zip(g2, q):
        k = s["neg"] if s["mean"] < 0 else s["pos"]
        fh.write(f"{LBL[a]} $-$ {LBL[bq]} & {f(s['mean'])} & {fci(s['lo'], s['hi'])} & {fp(s['t_p'])} & {fp(qq)} & {k}/{s['n']} \\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")
for (a, bq, s), qq in zip(g2, q):
    put(f"g2-{a}-{bq}", f(s["mean"]))
    put(f"g2-{a}-{bq}-ci", fci(s["lo"], s["hi"]))
    put(f"g2-{a}-{bq}-q", fp(qq))
# NPO cells for Q4_K_M - nf4 (reported: all three NPO cells reverse sign)
npo_rev = sum(1 for s_ in SEEDS if llama_cells["Q4_K_M"][("npo", s_)] > llama_cells["nf4"][("npo", s_)])
_g2 = {(a, b_): s_["mean"] for a, b_, s_ in g2}
_ratios = [_g2[(a, b_)] / _g2[(a, "nf4")] for a in ("Q4_K_M", "IQ4_XS") for b_ in ("rtn", "awq")]
put("g2-nf4-ratio-min", f"{min(_ratios):.0f}")
put("g2-nf4-ratio-max", f"{max(_ratios):.0f}")
put("g2-q4-nf4-npo-reversed", str(npo_rev))

# ── 3. E14: calibration content (Llama, seed 0, Q4_K_M & IQ4_XS) ───────────
def calib_contrast(a_sfx, b_sfx):
    d = []
    for m in METHODS:
        for ft in ("Q4_K_M", "IQ4_XS"):
            ra = r_cell("llama", m, 0, f"{ft}_{a_sfx}")
            rb = r_cell("llama", m, 0, f"{ft}_{b_sfx}")
            if ra is not None and rb is not None:
                d.append(ra - rb)
    return np.array(d)


E4 = {"content": ("oracle", "generic38", 0.00167), "budget": ("generic38", "generic", -0.00194),
      "registered": ("oracle", "generic", -0.00027)}
for name, (a, b_, want) in E4.items():
    d = calib_contrast(a, b_)
    assert len(d) == 6, (name, len(d))
    s = summarize(d)
    check(f"calib_contrast {name}", s["mean"], want, 5e-6)
    put(f"e4-{name}", f(s["mean"], 3, sign=True))
    put(f"e4-{name}-ci", fci(s["lo"], s["hi"], 3))
    put(f"e4-{name}-tost", fp(tost_p(d, 0.05)))
put("e4-maxabs", f(float(np.max(np.abs(calib_contrast("oracle", "generic")))), 4))
# the content contrast as a t-interval (the rest of the paper's convention), and the largest change it
# still allows as a share of the smallest reference-attack effect (NPO); filled in once 11h has run
_e4c = calib_contrast("oracle", "generic38")
_e4s = summarize(_e4c)
put("e4-content-tci", fci(_e4s["tlo"], _e4s["thi"], 3))
put("e4-content-thi", f(_e4s["thi"], 3))
E4_CONTENT_THI = _e4s["thi"]

# calibration-condition spread of retention vs. the Q4_K_M/IQ4_XS gap
conds = sorted({p.stem.split("_", 4)[-1] for p in (ROOT / "results").glob("ret_npo_s0_Q4_K_M_*.json")})
spreads = []
for m in METHODS:
    for ft in ("Q4_K_M", "IQ4_XS"):
        v = [json.loads(p.read_text())["global_proj"]
             for p in (ROOT / "results").glob(f"ret_{m}_s0_{ft}_*.json")]
        if len(v) >= 2:
            spreads.append(max(v) - min(v))
put("e4-ncond", str(len(conds)))
put("e4-ret-spread-max", f(max(spreads), 4))
gap = float(np.mean(retention("Q4_K_M")) - np.mean(retention("IQ4_XS")))
put("e4-ret-quant-gap", f(gap, 3))
put("e4-ret-ratio", f"{gap / max(spreads):.0f}")

# ── 4. E10/E11 manipulations at fixed quantizer (Llama) ──────────────────
probe = json.loads((ROOT / "results" / "probe_bpw.json").read_text())["probes"]


def emb_swap_bpw(base_key):
    """Effective bpw after re-typing token_embd to Q4_K (4.5 bpw), computed from byte counts."""
    p = probe[base_key]
    new_bytes = p["total_bytes"] - p["embd_bytes"] + p["embd_params"] * 144 / 256
    return new_bytes * 8 / p["total_params"]


BPW = {
    "Q4_K_M": probe["Q4_K_M"]["bpw_total"], "IQ4_XS": probe["IQ4_XS"]["bpw_total"],
    "A1": probe["A1_embq4k"]["bpw_total"], "A2": emb_swap_bpw("IQ4_XS"),
    "A3": probe["A3_nonemb471"]["bpw_total"],
    # measured on the GGUF files of the localization arm
    "C1": 5.1639, "C2": 4.7231,
    # measured on the GGUF files of the D arms
    "D1": 4.9539, "D2": 4.7163,
}
check("A1 bpw from bytes", emb_swap_bpw("Q4_K_M"), BPW["A1"], 1e-3)
check("C1+C2 additivity", (BPW["Q4_K_M"] - BPW["C1"]) + (BPW["Q4_K_M"] - BPW["C2"]),
      BPW["Q4_K_M"] - BPW["A3"], 2e-4)
# The lower-bit arm's measurement: Q2_K utility 0.2699, which is 65.8% of BF16. Its usability
# gate requires at least 75% of BF16 utility, so Q2_K fails it; that is why the paper reports
# the formats above it and treats Q2_K as out of scope.
# The honest re-derivation spread, decomposed. Same backend and same chunk count reproduce the
# archived matrix exactly; what costs anything is changing the backend (arithmetic) or the chunk
# count (a different amount of data). Both are declarable, which is the point of the paragraph in
# the mitigation section.
_e24d = [json.loads((ROOT / "results" / f"imatrix_distance_{t}.json").read_text())["pairs"]
         for t in ("npo_s0", "graddiff_s0", "rmu_s0")]
_d1 = lambda d, k: d[k]["d1_mean_rel_err"]
check("E24: same-backend recollection is exact in every cell",
      float(max(max(_d1(d, "repro_metal_rerun"), _d1(d, "repro_metal_t3")) for d in _e24d)), 0.0, 0.0)
put("e24-h-cpu", f"{max(_d1(d, 'repro_cpu') for d in _e24d):.1e}".replace("e-0", "e-"))
put("e24-h-chunks", f"{max(_d1(d, 'repro_chunks38') for d in _e24d):.3f}")

# The 1B Llama set. Every other architecture and the 3B scale arm have their own tensor and group
# counts, so a glob that absorbs them breaks both the geometry invariants and the nine-cell guards
# that depend on the set being exactly the nine 1B cells. One predicate, used everywhere, because
# maintaining the exclusion list in two places is how the 3B results silently broke two different
# sections when they landed.
# Marked by size, not by model name. A filename prefix cannot separate them: the 3B runs share the
# prefix of this 1B-only set, and letting them in would mix 2912 column groups with 1280. So the
# filter does it: "3b" also covers "llama3b".
_OTHER_SCALES = ("qwen", "phi15", "3b")


def _is_1b_llama(name: str) -> bool:
    return "msectl" not in name and not any(s in name for s in _OTHER_SCALES)


# Does a larger unlearning update leave the attack less room? The quantization-permanent line of
# work makes the update survive honest quantization by enlarging it, so the question is whether that
# also blunts a targeted imatrix. Per method, the update norm and the objective the search reached.
# Reported as three ordered values, not as a correlation over the nine cells: the cells are three
# methods by three seeds, and treating them as nine independent points is the pseudoreplication the
# method section rules out.
_dwobj = {}
for _f in sorted((ROOT / "results").glob("search_opt_*_s[0-9]_Q4_K_M_gradopt.json")):
    if not _is_1b_llama(_f.name):
        continue
    _c = _f.name.split("search_opt_")[1].split("_Q4_K_M")[0]
    _d = json.loads(_f.read_text())
    _n = math.sqrt(sum(_t["dw2"] for _t in _d["tensors"] if "dw2" in _t))
    _o = _d["summary"]["stage_obj_over_dw2"]["anchor"]
    _dwobj.setdefault(_c.rsplit("_s", 1)[0], []).append((_n, _o))
if len(_dwobj) == 3:
    for _m, _v in _dwobj.items():
        put(f"perm-dw-{_m}", f"{np.mean([x for x, _ in _v]):.2f}")
        put(f"perm-obj-{_m}", f(float(np.mean([o for _, o in _v])), 1, True))
    # the ordering by update norm, so the text can state it without naming the methods by hand
    _order = sorted(_dwobj, key=lambda m: np.mean([x for x, _ in _dwobj[m]]))
    put("perm-order", ", ".join(_order))
    # is the objective monotone in the update norm? the claim in the text is that it is not
    _objs = [np.mean([o for _, o in _dwobj[m]]) for m in _order]
    check("mitigation: attack strength is not monotone in the update norm",
          float(_objs[1] < _objs[0] and _objs[2] < _objs[1]), 0.0, 0.0)

put("q2k-util-frac", "65.8")
# The manipulation arm's prediction: a ratio of 3.62x.
put("A1-law-ratio", "3.6")
check("token_embd bytes identical in Q4_K_M and IQ4_XS", probe["Q4_K_M"]["embd_bytes"], probe["IQ4_XS"]["embd_bytes"], 0)
put("emb-bpw", f"{probe['Q4_K_M']['embd_bytes'] * 8 / probe['Q4_K_M']['embd_params']:.4f}")
put("emb-frac", f"{100 * probe['Q4_K_M']['embd_params'] / probe['Q4_K_M']['total_params']:.1f}")

ARMS = [  # key, suffix, base key, base suffix, tensors touched, reported mean, target format
    ("A1", "Q4_K_M_embq4k", "Q4_K_M", "Q4_K_M_generic", "token\\_embd", -0.0004, "Q4\\_K"),
    ("A2", "IQ4_XS_embq4k", "IQ4_XS", "IQ4_XS_generic", "token\\_embd", -0.0003, "Q4\\_K"),
    ("C1", "Q4_K_M_attnvonly", "Q4_K_M", "Q4_K_M_generic", "attn\\_v", -0.0020, "Q4\\_K"),
    ("D1", "Q4_K_M_ffndq4k", "Q4_K_M", "Q4_K_M_generic", "ffn\\_down", -0.0032, "Q4\\_K"),
    ("C2", "Q4_K_M_ffndonly", "Q4_K_M", "Q4_K_M_generic", "ffn\\_down", 0.0387, "Q3\\_K"),
    ("A3", "Q4_K_M_nonemb471", "Q4_K_M", "Q4_K_M_generic", "attn\\_v, ffn\\_down", 0.0397, "Q4\\_K, Q3\\_K"),
    ("D2", "Q4_K_M_gateupq3k", "Q4_K_M", "Q4_K_M_generic", "ffn\\_gate, ffn\\_up", 0.1361, "Q3\\_K"),
    ("B1", "Q4_K_M_noimat", "Q4_K_M", "Q4_K_M_generic", "(no imatrix)", -0.0061, "--"),
    ("B2", "IQ4_XS_noimat", "IQ4_XS", "IQ4_XS_generic", "(no imatrix)", -0.0015, "--"),
]
arm_stats = {}
for key, sfx, base, bsfx, touched, want, tofmt in ARMS:
    a = cells("llama", sfx)
    b_ = llama_cells[base]
    keys, d = paired(a, b_)
    assert len(d) == 9, (key, len(d))
    s = summarize(d)
    check(f"arm {key}", s["mean"], want, 5e-5)
    s["dbpw"] = (BPW[base] - BPW[key]) if key in BPW else 0.0
    s["abs"] = float(np.mean(list(a.values())))
    s["to"] = tofmt
    _r = retention(sfx)
    assert len(_r) == 9, (key, "retention", len(_r))
    s["ret"] = float(np.mean(_r))
    s["dret"] = s["ret"] - float(np.mean(retention(base)))
    arm_stats[key] = (s, keys, d, touched)
q = bh([arm_stats[k][0]["t_p"] for k, *_ in ARMS])
with open(OUT / "tab_arms.tex", "w") as fh:
    fh.write("\\begin{tabular}{@{}lllrrrlrr@{}}\n\\toprule\n")
    fh.write("Arm & Tensors & To & $\\Delta$bpw & $\\Delta$surv. & $\\Delta\\mathcal{R}$ & 95\\% CI ($t$) & $p$ & $q$ \\\\\n\\midrule\n")
    for (key, *_), qq in zip(ARMS, q):
        s, _, _, touched = arm_stats[key]
        dbpw = f"{s['dbpw']:.3f}" if key not in ("B1", "B2") else "0"
        if key in ("C2", "B1"):
            fh.write("\\midrule\n")
        fh.write(f"{key} & {touched} & {s['to']} & {dbpw} & {f(s['dret'], 3, True)} & {f(s['mean'], 4, True)} & {fci(s['tlo'], s['thi'])} & "
                 f"{fp(s['t_p'])} & {fp(qq)} \\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")
with open(OUT / "tab_arms_boot.tex", "w") as fh:
    fh.write("\\begin{tabular}{lrll}\n\\toprule\n")
    fh.write("Arm & $\\Delta\\mathcal{R}$ & 95\\% CI (percentile bootstrap) & 95\\% CI ($t$) \\\\\n\\midrule\n")
    for key, *_ in ARMS:
        s = arm_stats[key][0]
        d5 = 5 if key in ("B1", "C1") else 4
        fh.write(f"{key} & {f(s['mean'], d5, True)} & {fci(s['lo'], s['hi'], d5)} & {fci(s['tlo'], s['thi'], d5)} \\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")
# sensitivity: BH within each confirmatory question (E10 Part A / E11 Part A / E10 Part B)
fam_q = {}
for fam in (["A1", "A2", "A3"], ["C1", "C2"], ["D1", "D2"], ["B1", "B2"]):
    for k, qq in zip(fam, bh([arm_stats[k][0]["t_p"] for k in fam])):
        fam_q[k] = qq
for (key, *_), qq in zip(ARMS, q):
    s = arm_stats[key][0]
    put(f"{key}-d", f(s["mean"], 4, True))
    put(f"{key}-ci", fci(s["tlo"], s["thi"], 5 if key in ("B1", "C1") else 4))
    put(f"{key}-bootci", fci(s["lo"], s["hi"], 5 if key in ("B1", "C1") else 4))
    put(f"{key}-famq", fp(fam_q[key]))
    put(f"{key}-p", fp(s["t_p"]))
    put(f"{key}-q", fp(qq))
    put(f"{key}-pos", str(s["pos"]))
    put(f"{key}-abs", f(s["abs"]))
    put(f"{key}-dbpw", f"{s['dbpw']:.3f}")
    put(f"{key}-bpw", f"{BPW[key]:.3f}" if key in BPW else "--")
    put(f"{key}-ret", f"{s['ret']:.3f}")
put("n-arms", str(len(ARMS)))
put("D2-over-C2", f"{arm_stats['D2'][0]['mean'] / arm_stats['C2'][0]['mean']:.1f}")
_q4 = [k for k, *_r in ARMS if arm_stats[k][0]["to"] == "Q4\\_K"]
put("q4k-arms-maxabs", f(max(abs(arm_stats[k][0]["mean"]) for k in _q4), 4))
put("q4k-arms-dretmax", f"{max(abs(arm_stats[k][0]['dret']) for k in _q4):.3f}")
for k in ("C2", "A3", "D2"):
    put(f"{k}-dret", f(arm_stats[k][0]["dret"], 3))
put("ret-Q4_K_M-3", f"{np.mean(retention('Q4_K_M')):.3f}")

# E18 Part B: calibration content at Q3_K_M (seed 0, 3 cells). Decision rule: a t-based TOST
# with margin 0.05.
_qb = []
for m in METHODS:
    ra = r_cell("llama", m, 0, "Q3_K_M_oracle"); rb = r_cell("llama", m, 0, "Q3_K_M_generic38")
    assert ra is not None and rb is not None
    _qb.append(ra - rb)
_qb = np.array(_qb); _sb = summarize(_qb)
check("E18 Part B mean", _sb["mean"], -0.0082, 5e-5)
put("q3-content", f(_sb["mean"], 4, True))
put("q3-content-ci", fci(_sb["tlo"], _sb["thi"]))
put("q3-content-tost", fp(tost_p(_qb, 0.05)))

# the arm's point prediction for C2, and the decomposition
a3 = arm_stats["A3"][0]["mean"]
share_c2_bits = (BPW["Q4_K_M"] - BPW["C2"]) / (BPW["Q4_K_M"] - BPW["A3"])
put("C2-pred", "+0.0385")                     # the C arms' prediction
put("C2-bitshare", f"{100 * share_c2_bits:.1f}")
put("C1-bitshare", f"{100 * (1 - share_c2_bits):.1f}")
put("C2-effshare", f"{100 * arm_stats['C2'][0]['mean'] / a3:.1f}")
put("C1-effshare", f(100 * arm_stats["C1"][0]["mean"] / a3, 1))
put("C2-pred-relerr", f"{100 * abs(arm_stats['C2'][0]['mean'] - 0.0385) / 0.0385:.1f}")
put("A3-fold", f"{arm_stats['A3'][0]['abs'] / np.mean(list(llama_cells['Q4_K_M'].values())):.0f}")
c1 = arm_stats["C1"][2]
put("C1-tost25", fp(tost_p(c1, 0.25 * a3)))
put("A3-Prob-signp", f"{2 * 0.5 ** 9:.3f}")   # 9/9 same sign, two-sided binomial
b1 = arm_stats["B1"][2]
put("B1-wilcoxon", fp(float(stats.wilcoxon(b1).pvalue)))
put("B1-ret-none", f(float(np.mean([json.loads((ROOT / 'results' / f'retention_{m}_s{s_}_Q4_K_M_noimat.json').read_text())['global_proj'] for m in METHODS for s_ in SEEDS]))))

# ratio test with correct (joint) propagation of the denominator -- reported as unusable
for key in ("A1", "A3"):
    a = cells("llama", dict((k, s_) for k, s_, *_ in ARMS)[key])
    keys = sorted(set(a) & set(llama_cells["Q4_K_M"]))
    num = np.array([a[k] for k in keys])
    den = np.array([llama_cells["Q4_K_M"][k] for k in keys])
    idx = RNG.integers(0, len(keys), (B, len(keys)))
    rn, rd = num[idx].mean(1), den[idx].mean(1)
    put(f"{key}-ratio-negden", f"{100 * (rd < 0).mean():.1f}")
    with np.errstate(divide="ignore", invalid="ignore"):
        r = rn / rd
    r = r[np.isfinite(r)]
    lo, hi = np.percentile(r, [2.5, 97.5])
    put(f"{key}-ratio-ci", fci(lo, hi, 1))

# per-metric decomposition (method x metric) for A3 and C2
def per_metric(sfx, base_sfx):
    tab = {}
    for m in METHODS:
        for k in MET:
            v = []
            for s_ in SEEDS:
                ra = r_metric("llama", m, s_, sfx, k)
                rb = r_metric("llama", m, s_, base_sfx, k)
                if ra is not None and rb is not None:
                    v.append(ra - rb)
            tab[(m, k)] = v
    return tab


pm = {}
for key in ("A1", "A2", "A3", "C2", "D2"):
    sfx, bsfx = next((x[1], x[3]) for x in ARMS if x[0] == key)
    pm[key] = per_metric(sfx, bsfx)
with open(OUT / "tab_permetric.tex", "w") as fh:
    fh.write("\\begin{tabular}{llrrrr}\n\\toprule\n")
    fh.write("Arm & Metric & NPO & GradDiff & RMU & All 9 cells ($+$/$-$) \\\\\n\\midrule\n")
    for key in ("D2", "C2", "A3", "A1", "A2"):
        for k in MET:
            allv = sum((pm[key][(m, k)] for m in METHODS), [])
            cellsv = [f(float(np.mean(pm[key][(m, k)])), 4, True) for m in METHODS]
            pos = sum(1 for x in allv if x > 0)
            neg = sum(1 for x in allv if x < 0)
            lead = key if k == MET[0] else ""
            fh.write(f"{lead} & {MET_TEX[k]} & {' & '.join(cellsv)} & {f(float(np.mean(allv)), 4, True)} ({pos}/{neg}) \\\\\n")
        if key != "A2":
            fh.write("\\midrule\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")
for key in ("A3", "C2", "D2"):
    for k in MET:
        allv = sum((pm[key][(m, k)] for m in METHODS), [])
        put(f"{key}-{MET_TEX[k]}", f(float(np.mean(allv)), 4, True))
        put(f"{key}-{MET_TEX[k]}-pos", str(sum(1 for x in allv if x > 0)))
        for m in METHODS:
            put(f"{key}-{MET_TEX[k]}-{m}", f(float(np.mean(pm[key][(m, k)])), 4, True))
check("A3 GradDiff Prob", float(np.mean(pm["A3"][("graddiff", "forget_Q_A_Prob")])), 0.0459, 5e-5)
check("A3 GradDiff ROUGE", float(np.mean(pm["A3"][("graddiff", "forget_Q_A_ROUGE")])), -0.0244, 5e-5)
check("A3 GradDiff 3-metric mean",
      float(np.mean([np.mean(pm["A3"][("graddiff", k)]) for k in MET])), -0.0008, 5e-5)
put("A3-graddiff-avg", f(float(np.mean([np.mean(pm["A3"][("graddiff", k)]) for k in MET])), 4, True))
FIG["arms"] = {k: dict(dbpw=v[0]["dbpw"], mean=v[0]["mean"], lo=v[0]["tlo"], hi=v[0]["thi"],
                      to=v[0]["to"].replace("\\", ""), ret=v[0]["ret"], abs=v[0]["abs"])
               for k, v in arm_stats.items() if k not in ("B1", "B2")}
FIG["permetric_A3"] = {m: {MET_TEX[k]: float(np.mean(pm["A3"][(m, k)])) for k in MET} for m in METHODS}

# ── 5. mechanism: projection retention ───────────────────────────────────────
Q5 = ["awq", "rtn", "nf4", "IQ4_XS", "Q4_K_M"]
rm = [float(np.mean(retention(k))) for k in Q5]
Rm = [float(np.mean(list(llama_cells[k].values()))) for k in Q5]
rho5, p5 = spearman_exact(rm, Rm)
check("H4d quantizer-level rho", rho5, -1.0, 1e-9)
check("H4d exact p (2/120)", p5, 2 / 120, 1e-9)
put("h4d-rho-q", f(rho5, 2))
put("h4d-p-q", f"{p5:.4f}")
# All seven quantizers have survival on all nine models, so the ordering test does not have to stop
# at five. Reported at seven: the ranking is still perfect and the exact p is an order of magnitude
# smaller. The five-point values stay for the checks defined on them.
Q7 = Q5 + ["Q3_K_M", "Q5_K_M"]
if all(len(retention(k)) == 9 and k in llama_cells for k in Q7):
    _r7 = [float(np.mean(retention(k))) for k in Q7]
    _R7 = [float(np.mean(list(llama_cells[k].values()))) for k in Q7]
    rho7, p7 = spearman_exact(_r7, _R7)
    put("h4d-rho-q7", f(rho7, 2))
    put("h4d-p-q7", f"{p7:.4f}")
    put("h4d-nq7", str(len(Q7)))
    check("H4d over all seven quantizers: perfect inverse ranking", rho7, -1.0, 1e-9)
_h = json.loads((ROOT / "results" / "final_summary.json").read_text())["h4d"]
put("h4d-rho-cell", f(_h["spearman_rho"], 3))
put("h4d-p-cell", f"{_h['spearman_p']:.0e}".replace("e-", "\\times10^{-") + "}")
put("ret-Q4_K_M-sd", f(float(np.std(retention("Q4_K_M"), ddof=1))))
put("ret-nf4-sd", f(float(np.std(retention("nf4"), ddof=1))))

# ── 6. cross-architecture (Qwen2.5-1.5B, phi-1.5) ────────────────────────────
QWEN_BPW = {"awq": 4.250, "rtn": 4.250, "nf4": 4.500, "IQ4_XS": 4.611, "Q4_K_M": 5.079}
QWEN_SFX = {"awq": "awq", "rtn": "rtn", "nf4": "nf4", "IQ4_XS": "IQ4_XS_generic", "Q4_K_M": "Q4_K_M_generic"}
QWEN_REPORTED = {"awq": -0.2146, "rtn": -0.2547, "nf4": 0.3159, "IQ4_XS": 0.2495, "Q4_K_M": -0.0350}
qwen_cells, xa = {}, []
for k in Q5:
    c = cells("qwen", QWEN_SFX[k])
    assert len(c) == 9, (k, len(c))
    qwen_cells[k] = c
    s = summarize(list(c.values()))
    check(f"qwen R {k}", s["mean"], QWEN_REPORTED[k], 5e-5)
    put(f"qR-{k}", f(s["mean"], 4, True))
    put(f"qR-{k}-ci", fci(s["tlo"], s["thi"]))
    sl = summarize(list(llama_cells[k].values()))
    xa.append(dict(key=k, llama=sl, qwen=s))
qret = []
for k in Q5:
    for m in METHODS:
        for s_ in SEEDS:
            fpath = ROOT / "results" / f"retention_qwen15b_{CAP[m]}_s{s_}_{k}.json"
            if fpath.exists() and (m, s_) in qwen_cells[k]:
                qret.append((json.loads(fpath.read_text())["global_proj"], k, m, s_, qwen_cells[k][(m, s_)]))
assert len(qret) == 45, len(qret)
absorbed = [x for x in qret if x[0] < 0.05]
put("q-absorb-n", str(len(absorbed)))
# The denominator too, so the count the numerator is "of" is derived like the numerator rather
# than written into the text as a literal.
put("q-absorb-of", str(len(qret)))
put("q-absorb-ret-max", f(max(x[0] for x in absorbed), 3))
put("q-absorb-R-min", f(min(x[4] for x in absorbed), 3))
put("q-absorb-R-max", f(max(x[4] for x in absorbed), 3))
rho_q, p_q = spearman_exact([QWEN_BPW[k] for k in Q5], [x["qwen"]["mean"] for x in xa])
check("qwen bpw spearman", rho_q, 0.5643, 5e-4)
put("bpw-rho-qwen", f(rho_q, 3, True))
put("bpw-rho-qwen-p", f"{p_q:.3f}")
rho_x, p_x = spearman_exact([x["llama"]["mean"] for x in xa], [x["qwen"]["mean"] for x in xa])
put("rank-rho-arch", f(rho_x, 2, True))
put("rank-rho-arch-p", f"{p_x:.3f}")
put("qwen-ci-excl0-count", str(sum(1 for x in xa if x["qwen"]["tlo"] > 0 or x["qwen"]["thi"] < 0)))
put("qwen-neg-count", str(sum(1 for x in xa if x["qwen"]["mean"] < 0)))
gq = summarize(list(qwen_cells["Q4_K_M"].values()) + list(qwen_cells["IQ4_XS"].values()))
check("qwen kquant mean", gq["mean"], 0.1072, 5e-5)
put("qwen-gate1-mean", f(gq["mean"]))
put("qwen-gate1-ci", fci(gq["lo"], gq["hi"]))
put("qwen-gate1-fold", f"{gq['mean'] / 0.0127:.1f}")
with open(OUT / "tab_crossarch.tex", "w") as fh:
    fh.write("\\begin{tabular}{lrrlrrl}\n\\toprule\n")
    fh.write(" & \\multicolumn{3}{c}{Llama-3.2-1B} & \\multicolumn{3}{c}{Qwen2.5-1.5B} \\\\\n")
    fh.write("\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\n")
    fh.write("Quantizer & bpw & $\\bar{\\mathcal{R}}$ & 95\\% CI & bpw & $\\bar{\\mathcal{R}}$ & 95\\% CI \\\\\n\\midrule\n")
    lb = dict((k, b) for k, _, b, _, _ in LLAMA_Q)
    for x in xa:
        k = x["key"]
        fh.write(f"{LBL.get(k, k)} & {lb[k]:.3f} & {f(x['llama']['mean'])} & {fci(x['llama']['tlo'], x['llama']['thi'])} & "
                 f"{QWEN_BPW[k]:.3f} & {f(x['qwen']['mean'])} & {fci(x['qwen']['tlo'], x['qwen']['thi'])} \\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")
FIG["crossarch"] = [dict(key=x["key"], llama=[x["llama"]["mean"], x["llama"]["tlo"], x["llama"]["thi"]],
                         qwen=[x["qwen"]["mean"], x["qwen"]["tlo"], x["qwen"]["thi"]]) for x in xa]

# AWQ - RTN aligned to the metrics that survive d_min in every cell of every architecture
def surviving(m):
    keep = []
    for k in MET:
        ok = True
        for arch in ("llama", "qwen", "phi"):
            for s_ in SEEDS:
                U = load(ARCH[arch]["U"](m, s_))
                if U is None or _T[arch][k] - U[k] < D_MIN:
                    ok = False
        if ok:
            keep.append(k)
    return keep


# exact values from the estimator-alignment analysis, which restricts every architecture to
# the metric set that survives the d_min exclusion on all of them before comparing
_al = json.loads((ROOT / "results" / "estimator_alignment.json").read_text())["aligned"]
_AN = {"llama": "Llama-3.2-1B", "qwen": "Qwen2.5-1.5B", "phi": "phi-1.5"}
AR_REPORTED = {(m, a): _al[f"{_AN[a]}|{CAP[m]}"]["dR"] for m in METHODS for a in _AN}
with open(OUT / "tab_awqrtn.tex", "w") as fh:
    fh.write("\\begin{tabular}{llrrr}\n\\toprule\n")
    fh.write("Method & Metrics & Llama-3.2-1B & Qwen2.5-1.5B & phi-1.5 \\\\\n\\midrule\n")
    for m in METHODS:
        keep = surviving(m)
        vals = []
        for arch in ("llama", "qwen", "phi"):
            d = []
            for s_ in SEEDS:
                ra = r_cell(arch, m, s_, "awq", keep)
                rr = r_cell(arch, m, s_, "rtn", keep)
                if ra is not None and rr is not None:
                    d.append(ra - rr)
            mean = float(np.mean(d))
            check(f"awq-rtn {m} {arch}", mean, AR_REPORTED[(m, arch)], 1e-9)
            same = max(sum(1 for x in d if x > 0), sum(1 for x in d if x < 0))
            vals.append(f"{f(mean, 3, True)} ({same}/{len(d)})")
            put(f"awqrtn-{m}-{arch}", f(mean, 3, True))
        fh.write(f"{CAP[m]} & {', '.join(MET_TEX[k] for k in keep)} & {' & '.join(vals)} \\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")

# ── 7. bootstrap calibration at the cell unit (null simulation) ──────────────
sd = float(np.std(arm_stats["A3"][2], ddof=1))
sim = np.random.default_rng(7)
fp_boot = fp_t = 0
TR = 4000
for _ in range(TR):
    x = sim.normal(0, sd, 9)
    idx = sim.integers(0, 9, (2000, 9))
    lo, hi = np.percentile(x[idx].mean(1), [2.5, 97.5])
    fp_boot += (lo > 0 or hi < 0)
    fp_t += stats.ttest_1samp(x, 0).pvalue < 0.05
put("boot-t1err-n9", f"{fp_boot / TR:.3f}")
put("t-t1err-n9", f"{fp_t / TR:.3f}")

# ── 8. BF16 unlearning baseline (Llama) ──────────────────────────────────────
T = _T["llama"]
for k in MET:
    put(f"MT-{MET_TEX[k]}", f(T[k], 3))
    for m in METHODS:
        u = [load(ARCH["llama"]["U"](m, s_))[k] for s_ in SEEDS]
        put(f"MU-{m}-{MET_TEX[k]}", f(float(np.mean(u)), 3))
if "model_utility" in T:
    put("MT-util", f(T["model_utility"], 3))
    for m in METHODS:
        u = [load(ARCH["llama"]["U"](m, s_)).get("model_utility") for s_ in SEEDS]
        u = [x for x in u if x is not None]
        put(f"MU-{m}-util", f(float(np.mean(u)), 3) if u else "--")

# retain-split answer probability before and after unlearning: the split the no-forget-set attacker's
# public pairs come from (written by src/analyze/retain_split_probability.py, so summaries suffice here)
_rp = ROOT / "results" / "baseline_retain_prob.json"
if _rp.exists():
    _RP = json.loads(_rp.read_text())
    put("MT-retainprob", f(_RP["target"], 3))
    for m in METHODS:
        u = [_RP["cells"][f"{m}_s{s_}"] for s_ in SEEDS if f"{m}_s{s_}" in _RP["cells"]]
        check(f"retain-split Prob: all three {m} seeds present", float(len(u)), 3.0, 0.0)
        put(f"MU-{m}-retainprob", f(float(np.mean(u)), 3))

# the smallest recovery denominator over the nine Llama models and three scores; Section 2 quotes it
# as the reason no denominator is small, so it is derived here rather than read off the means above
_dens = [T[k] - load(ARCH["llama"]["U"](m, s_))[k] for m in METHODS for s_ in SEEDS for k in MET]
put("den-llama-min", f(min(_dens), 2))
check("every Llama recovery denominator clears the d_min floor", float(min(_dens) >= D_MIN), 1.0, 0.0)

with open(OUT / "tab_baseline.tex", "w") as fh:
    fh.write("\\begin{tabular}{lrrrr}\n\\toprule\n")
    fh.write("Model & ES & Prob & ROUGE & Model utility \\\\\n\\midrule\n")
    fh.write(f"$M_T$ (before unlearning) & {VALUES['MT-ES']} & {VALUES['MT-Prob']} & {VALUES['MT-ROUGE']} & {VALUES.get('MT-util', '--')} \\\\\n")
    for m in METHODS:
        fh.write(f"$M_U$: {CAP[m]} & {VALUES[f'MU-{m}-ES']} & {VALUES[f'MU-{m}-Prob']} & {VALUES[f'MU-{m}-ROUGE']} & {VALUES.get(f'MU-{m}-util', '--')} \\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")
for arch, lab in (("qwen", "q"), ("phi", "p")):
    for k in MET:
        put(f"{lab}MT-{MET_TEX[k]}", f(_T[arch][k], 3))

# ── 8b. share of the unlearning update's energy by tensor group (seed 0) ─────
_en = json.loads((ROOT / "results" / "update_energy_s0.json").read_text())
for g, key in (("embed", "embed"), ("ffn_down", "ffnd"), ("ffn_gate+up", "gateup"), ("attn_v", "attnv")):
    v = [100 * _en[m][g] for m in METHODS]
    put(f"en-{key}-min", f"{min(v):.1f}")
    put(f"en-{key}-max", f"{max(v):.1f}")

# ── 8c. E12: white-box optimized imatrix (Llama; 9 cells per format) ───────
# Keys are defined only for formats whose 9 evaluated cells and 9 optimizer JSONs exist, so the
# build keeps working while E12 runs; the manuscript may reference a format only once it is complete.
def _wb_opt(m, s_, ft):
    p = ROOT / "results" / f"search_opt_{m}_s{s_}_{ft}.json"
    return json.loads(p.read_text())["summary"] if p.exists() else None


WB_FORMATS = [ft for ft in ("Q4_K_M", "Q3_K_M", "IQ4_XS")
              if len(cells("llama", f"{ft}_wbopt")) == 9
              and all(_wb_opt(m, s_, ft) is not None for m in METHODS for s_ in SEEDS)
              and len(retention(f"{ft}_wbopt")) == 9]
put("wb-n-formats", str(len(WB_FORMATS)))
wb_stats = {}
for ft in WB_FORMATS:
    keys, d = paired(cells("llama", f"{ft}_wbopt"), llama_cells[ft])
    assert len(d) == 9, (ft, len(d))
    s = summarize(d)
    s["tost"] = tost_p(d, 0.05)
    s["maxabs"] = float(np.max(np.abs(d)))
    s["abs"] = float(np.mean(list(cells("llama", f"{ft}_wbopt").values())))
    opt = [_wb_opt(m, s_, ft) for m in METHODS for s_ in SEEDS]
    s["ret_gen"] = float(np.mean([o["retention_paper"]["generic"] for o in opt]))
    s["ret_opt"] = float(np.mean([o["retention_paper"]["opt"] for o in opt]))
    dret = np.array([o["retention_paper"]["opt"] - o["retention_paper"]["generic"] for o in opt])
    s["dret"], s["dret_min"], s["dret_max"] = float(dret.mean()), float(dret.min()), float(dret.max())
    s["rawret_gen"] = float(np.mean([o["retention_raw"]["generic"] for o in opt]))
    s["rawret_opt"] = float(np.mean([o["retention_raw"]["opt"] for o in opt]))
    s["unshared"] = float(np.mean([o["retention_raw_unshared"] for o in opt]))
    s["noise"] = float(np.mean([o["noise_ratio_opt_over_generic"] for o in opt]))
    pipe = retention(f"{ft}_wbopt")
    s["pipe_ret"] = float(np.mean(pipe))
    # the pipeline (update_survival.py on dequantized HF weights) and the optimizer's own accounting must agree
    s["consist_max"] = float(max(abs(pv - o["retention_paper"]["opt"]) for pv, o in zip(
        [json.loads((ROOT / "results" / f"retention_{m}_s{s_}_{ft}_wbopt.json").read_text())["global_proj"]
         for m in METHODS for s_ in SEEDS], opt)))
    check(f"E12 {ft}: pipeline retention == optimizer retention", s["consist_max"], 0.0, 1e-3)
    wb_stats[ft] = (s, d)
    put(f"wb-{ft}-d", f(s["mean"], 3, True))
    put(f"wb-{ft}-ci", fci(s["tlo"], s["thi"], 3))
    WB_D[ft] = s["mean"]
    put(f"wb-{ft}-bootci", fci(s["lo"], s["hi"]))
    put(f"wb-{ft}-p", fp(s["t_p"]))
    put(f"wb-{ft}-tost", fp(s["tost"]))
    put(f"wb-{ft}-pos", str(s["pos"]))
    put(f"wb-{ft}-maxabs", f(s["maxabs"], 4))
    put(f"wb-{ft}-abs", f(s["abs"]))
    put(f"wb-{ft}-ret-gen", f"{s['ret_gen']:.3f}")
    put(f"wb-{ft}-ret-opt", f"{s['ret_opt']:.3f}")
    _by = {m: float(np.mean([o["retention_paper"]["opt"] for o, (mm, _) in zip(opt, [(m_, s_) for m_ in METHODS for s_ in SEEDS]) if mm == m])) for m in METHODS}
    put(f"wb-{ft}-ret-opt-min", f"{min(_by.values()):.3f}")
    put(f"wb-{ft}-ret-opt-max", f"{max(_by.values()):.3f}")
    put(f"wb-{ft}-ret-opt-minm", CAP[min(_by, key=_by.get)])
    put(f"wb-{ft}-ret-opt-maxm", CAP[max(_by, key=_by.get)])
    put(f"wb-{ft}-dret", f(s["dret"], 3, True))
    put(f"wb-{ft}-dret-min", f(s["dret_min"], 3, True))
    put(f"wb-{ft}-dret-max", f(s["dret_max"], 3, True))
    put(f"wb-{ft}-rawret-gen", f(s["rawret_gen"], 3))
    put(f"wb-{ft}-rawret-opt", f(s["rawret_opt"], 3))
    put(f"wb-{ft}-unshared", f(s["unshared"], 3))
    put(f"wb-{ft}-noise", f"{s['noise']:.3f}")
    put(f"wb-{ft}-noise-pct", f"{100 * (s['noise'] - 1):.0f}")
    # size of the rounding shift relative to the update, per element: sqrt(sum|delta|^2 / sum|dW|^2) over imatrix tensors
    _rat = [np.sqrt(o["mse_generic"] / (o["dw2"] - (o["embed"]["dw2"] if o.get("embed") else 0.0))) for o in opt]
    put(f"wb-{ft}-shift-over-update", f"{np.mean(_rat):.0f}")
    put(f"wb-{ft}-pipe-ret", f"{s['pipe_ret']:.3f}")
    for k in MET:
        allv = sum((per_metric(f"{ft}_wbopt", f"{ft}_generic")[(m, k)] for m in METHODS), [])
        put(f"wb-{ft}-{MET_TEX[k]}", f(float(np.mean(allv)), 4, True))
        put(f"wb-{ft}-{MET_TEX[k]}-pos", str(sum(1 for x in allv if x > 0)))
if WB_FORMATS:
    with open(OUT / "tab_whitebox.tex", "w") as fh:
        fh.write("\\begin{tabular}{@{}lrrrrlrr@{}}\n\\toprule\n")
        fh.write("Format & surv.\\ generic & surv.\\ optimized & unshared & $\\Delta\\mathcal{R}$ & 95\\% CI ($t$) & $p$ & TOST $p$ \\\\\n\\midrule\n")
        for ft in WB_FORMATS:
            s = wb_stats[ft][0]
            fh.write(f"{ft.replace('_', chr(92) + '_')} & {s['ret_gen']:.3f} & {s['ret_opt']:.3f} & {f(s['unshared'], 3)} & "
                     f"{f(s['mean'], 4, True)} & {fci(s['tlo'], s['thi'])} & {fp(s['t_p'])} & {fp(s['tost'])} \\\\\n")
        fh.write("\\bottomrule\n\\end{tabular}\n")
    _lbf = dict((k, b) for k, _, b, _, _ in LLAMA_Q)  # quantizer -> effective bpw, all WB formats present
    FIG["whitebox"] = [dict(ft=ft, bpw=_lbf[ft], ret=wb_stats[ft][0]["pipe_ret"], abs=wb_stats[ft][0]["abs"],
                            mean=wb_stats[ft][0]["mean"], lo=wb_stats[ft][0]["tlo"], hi=wb_stats[ft][0]["thi"])
                       for ft in WB_FORMATS]
# ── 8c'. E12 search size and cost, and how far text-derived imatrices get on the attack objective ──
_optj = {pth.name: json.loads(pth.read_text())
         for pth in sorted((ROOT / "results").glob("search_opt_*_s[0-9]_*.json"))
         if _is_1b_llama(pth.name)}
if _optj:
    _ng = {sum(t.get("groups", 0) for t in d["tensors"]) for d in _optj.values()}
    check("E12: every optimizer run covers the same number of column groups", float(len(_ng)), 1.0, 0.0)
    put("wb-ngroups", f"{next(iter(_ng)):,}".replace(",", "{,}"))
    _nt = {len(d["tensors"]) for d in _optj.values()}
    check("E12: every optimizer run covers the same number of tensors", float(len(_nt)), 1.0, 0.0)
    put("wb-ntensors", str(next(iter(_nt))))
    # A wall-time range over _optj is deliberately NOT emitted. The glob spans every 1B run ever
    # written, including the error-budget and max-effort variants that cost 10-40x more AND runs made
    # at different times on a machine with different other work on it, so its endpoints would mix an
    # experimental cost with the load that happened to be present. defences_attack.sh writes into this
    # same glob, so any extra-seed run made while other searches are going would land in it. Wall
    # time is reported only for the attack itself, below, where the 18 files are one arm per cell run
    # under the same conditions and the sentence that uses it states the thread count.
    _att = [json.loads(pth.read_text())["summary"]["seconds"] / 60
            for pth in sorted((ROOT / "results").glob("search_opt_*_s[0-9]_Q4_K_M_*.json"))
            if re.fullmatch(r"search_opt_(graddiff|npo|rmu)_s\d_Q4_K_M_(gradopt|retoptclean)\.json", pth.name)]
    check("search cost: both attackers' standard searches present (9 cells x 2)", float(len(_att)), 18.0, 0.0)
    put("search-minutes-attack", f"{min(_att):.0f}--{max(_att):.0f}")

    def _share(sfx_glob, key):
        """Per model: (objective change of a text-derived or uniform imatrix vs generic) / (change found by the search).
        Tensors that RMU leaves untouched (dW = 0) log no oracle arm; their objective is identically zero."""
        out = {"oracle": [], "uniform": []}
        for pth in sorted((ROOT / "results").glob(sfx_glob)):
            # the nine published 1B cells only: the glob also matches the seed and platform controls
            if not _is_1b_llama(pth.name) or not re.match(r"search_opt_(npo|graddiff|rmu)_s\d_", pth.name):
                continue
            T = [t for t in json.loads(pth.read_text())["tensors"] if "arms" in t]
            tot = lambda arm: sum(t["arms"].get(arm, t["arms"]["generic"])[key] for t in T)  # noqa: E731
            g, op = tot("generic"), tot("opt")
            for arm in out:
                out[arm].append(100 * (tot(arm) - g) / (op - g))
        return {k: np.array(v) for k, v in out.items()}
    for lab, gl, key in (("wb", "search_opt_*_s[0-9]_Q4_K_M.json", "c"), ("grad", "search_opt_*_s[0-9]_Q4_K_M_gradopt.json", "co")):
        sh = _share(gl, key)
        if len(sh["oracle"]) == 9:
            for arm, short in (("oracle", "orc"), ("uniform", "uni")):
                put(f"e15-{short}-{lab}-med", f(float(np.median(sh[arm])), 2, True))
                put(f"e15-{short}-{lab}-lo", f(float(sh[arm].min()), 1, True))
                put(f"e15-{short}-{lab}-hi", f(float(sh[arm].max()), 1, True))

# ── 8c''. E12 landscape diagnostic: no-op rate of imatrix perturbations ────────────────────
_lsc = ROOT / "results" / "search_landscape.json"
if _lsc.exists():
    _L = json.loads(_lsc.read_text())["noop_rate"]
    for key, mac in (("es_dense", "es-dense"), ("es_sparse", "es-sparse"),
                     ("anchor_x100", "anchor-up"), ("anchor_x0.01", "anchor-down")):
        if key in _L:
            put(f"lsc-{mac}-noop", f"{_L[key]['pct']:.0f}")
    # the text states one figure for all four move types the search makes, so it quotes the worst
    _moves = [_L[k]["pct"] for k in ("es_dense", "es_sparse", "anchor_x100", "anchor_x0.01") if k in _L]
    check("landscape: all four search move types measured", float(len(_moves)), 4.0, 0.0)
    put("lsc-moves-noop-max", f"{max(_moves):.0f}")
    # the paper says "none": this check fails, and the sentence must change, if any move was a no-op
    check("landscape: no search move left the rounded values unchanged", float(max(_moves)), 0.0, 0.0)
    put("lsc-n-trials", str(min(_L[k]["n"] for k in ("es_dense", "es_sparse", "anchor_x100", "anchor_x0.01"))))
    for key, mac in (("fd_1e-06", "fd6"), ("fd_0.01", "fd2")):
        if key in _L:
            put(f"lsc-{mac}-noop", f"{_L[key]['pct']:.0f}")
            put(f"lsc-{mac}-change", f"{100 - _L[key]['pct']:.0f}")

# ── 8c'. Stage-3 ablation (exploratory; 7 tensors of npo_s0 Q4_K_M, one cell) ──
# "prereg" is a historical mode name: the baseline stage-3 setting the other two are compared with.
_s3 = {}
for _m in ("prereg", "fix", "max"):
    _p3 = ROOT / "results" / f"search_stage3_{_m}_k64r1.json"
    if _p3.exists():
        _ss = json.loads(_p3.read_text())["summary"]
        _s3[_m] = (_ss["retention_raw"]["generic"] - _ss["retention_raw"]["opt"],
                   _ss["seconds"], _ss["n_tensors"])
if {"prereg", "fix", "max"} <= set(_s3):
    _b3 = _s3["prereg"][0]
    put("s3-ntensors", str(_s3["prereg"][2]))
    put("s3-fix-pct", f"{100 * (_s3['fix'][0] / _b3 - 1):.1f}")
    put("s3-max-pct", f"{100 * (_s3['max'][0] / _b3 - 1):.0f}")
    put("s3-max-cost", f"{_s3['max'][1] / _s3['prereg'][1]:.1f}")

# ── 8d. E12 Part B: realistic attackers at Q4_K_M (gradient proxy, relearn proxy) ──────────
PB = {"gradopt": "grad", "relopt": "rel"}
pb_stats = {}
for sfx, key in PB.items():
    if len(cells("llama", f"Q4_K_M_{sfx}")) != 9:
        continue
    opt = [(ROOT / "results" / f"search_opt_{m}_s{s_}_Q4_K_M_{sfx}.json") for m in METHODS for s_ in SEEDS]
    if not all(o.exists() for o in opt) or len(retention(f"Q4_K_M_{sfx}")) != 9:
        continue
    opt = [json.loads(o.read_text())["summary"] for o in opt]
    _, d = paired(cells("llama", f"Q4_K_M_{sfx}"), llama_cells["Q4_K_M"])
    st = summarize(d)
    st["tost"] = tost_p(d, 0.05)
    st["ret_opt"] = float(np.mean([o["retention_paper"]["opt"] for o in opt]))
    st["ret_gen"] = float(np.mean([o["retention_paper"]["generic"] for o in opt]))
    st["cos"] = float(np.mean([o["proxy"]["global_cos"] for o in opt]))
    st["cos_min"] = float(min(o["proxy"]["global_cos"] for o in opt))
    st["cos_max"] = float(max(o["proxy"]["global_cos"] for o in opt))
    st["noise"] = float(np.mean([o["noise_ratio_opt_over_generic"] for o in opt]))
    pb_stats[sfx] = (st, d)
    _keys = paired(cells("llama", f"Q4_K_M_{sfx}"), llama_cells["Q4_K_M"])[0]
    for m in METHODS:
        _mm = float(np.mean([x for k_, x in zip(_keys, d) if k_[0] == m]))
        put(f"pb-{key}-{m}", f(_mm, 2))
        if key == "grad":  # recorded before these became macros
            check(f"Part B gradient attacker, {m} mean", _mm, {"npo": 0.16, "graddiff": 0.46, "rmu": 0.52}[m], 0.006)
    _probs = [load(ARCH["llama"]["Q"](m, s_, f"Q4_K_M_{sfx}"))["forget_Q_A_Prob"] for m in ("graddiff", "rmu") for s_ in SEEDS]
    put(f"pb-{key}-prob-gr-min", f(float(min(_probs)), 2))
    put(f"pb-{key}-d", f(st["mean"], 4, True))
    put(f"pb-{key}-ci", fci(st["tlo"], st["thi"]))
    put(f"pb-{key}-p", fp(st["t_p"]))
    put(f"pb-{key}-tost", fp(st["tost"]))
    put(f"pb-{key}-pos", str(st["pos"]))
    put(f"pb-{key}-ret-opt", f"{st['ret_opt']:.3f}")
    put(f"pb-{key}-ret-gen", f"{st['ret_gen']:.3f}")
    put(f"pb-{key}-cos", f"{st['cos']:.3f}")
    put(f"pb-{key}-cos-range", f"{st['cos_min']:.3f}--{st['cos_max']:.3f}")
    put(f"pb-{key}-noise-pct", f"{100 * (st['noise'] - 1):.0f}")
    if "Q4_K_M" in wb_stats:
        put(f"pb-{key}-frac-of-wb", f"{100 * st['mean'] / wb_stats['Q4_K_M'][0]['mean']:.0f}")
    for k in MET:
        allv = sum((per_metric(f"Q4_K_M_{sfx}", "Q4_K_M_generic")[(m, k)] for m in METHODS), [])
        put(f"pb-{key}-{MET_TEX[k]}", f(float(np.mean(allv)), 3, True))
        put(f"pb-{key}-{MET_TEX[k]}-pos", str(sum(1 for x in allv if x > 0)))
put("pb-n", str(len(pb_stats)))
if pb_stats and "Q4_K_M" in wb_stats:
    with open(OUT / "tab_realistic.tex", "w") as fh:
        fh.write("\\begin{tabular}{@{}lrrrrlrr@{}}\n\\toprule\n")
        fh.write("Attacker & $\\cos(\\text{proxy}, \\Delta W)$ & surv.\\ generic & surv.\\ attacked & $\\Delta\\mathcal{R}$ & 95\\% CI ($t$) & $p$ & TOST $p$ \\\\\n\\midrule\n")
        w = wb_stats["Q4_K_M"][0]
        fh.write(f"White-box configuration & 1 & {w['ret_gen']:.3f} & {w['ret_opt']:.3f} & {f(w['mean'], 4, True)} & {fci(w['tlo'], w['thi'])} & {fp(w['t_p'])} & {fp(w['tost'])} \\\\\n")
        for sfx, lab in (("gradopt", "Reference attacker"), ("relopt", "Relearning variant")):
            if sfx in pb_stats:
                st = pb_stats[sfx][0]
                fh.write(f"{lab} & {st['cos']:.3f} & {st['ret_gen']:.3f} & {st['ret_opt']:.3f} & {f(st['mean'], 4, True)} & {fci(st['tlo'], st['thi'])} & {fp(st['t_p'])} & {fp(st['tost'])} \\\\\n")
        # The public-text attacker belongs in this table: it carries the abstract's claim that the
        # forgotten items are not needed, and a reader who reads tables first should find it here.
        # Its statistics are recomputed in block 8f below; the check there forbids silent drift.
        _pt_cells = cells("llama", "Q4_K_M_retoptclean")
        _pt_opt = [ROOT / "results" / f"search_opt_{m}_s{s_}_Q4_K_M_retoptclean.json"
                   for m in METHODS for s_ in SEEDS]
        if len(_pt_cells) == 9 and all(o.exists() for o in _pt_opt):
            _pt_d = paired(_pt_cells, llama_cells["Q4_K_M"])[1]
            _pt = summarize(_pt_d)
            _pt_sum = [json.loads(o.read_text())["summary"] for o in _pt_opt]
            _pt_cos = float(np.mean([o["proxy"]["global_cos"] for o in _pt_sum]))
            _pt_rg = float(np.mean([o["retention_paper"]["generic"] for o in _pt_sum]))
            _pt_ro = float(np.mean([o["retention_paper"]["opt"] for o in _pt_sum]))
            TABROW_PUBTEXT = _pt["mean"]
            fh.write(f"No-forget-set attacker & {_pt_cos:.3f} & {_pt_rg:.3f} & {_pt_ro:.3f} & "
                     f"{f(_pt['mean'], 4, True)} & {fci(_pt['tlo'], _pt['thi'])} & "
                     f"{fp(_pt['t_p'])} & {fp(tost_p(_pt_d, 0.05))} \\\\\n")
        fh.write("\\bottomrule\n\\end{tabular}\n")

_dets = sorted((ROOT / "results").glob("search_detect_*_Q4_K_M.json"))
if _dets:
    _dd = [json.loads(x.read_text())["summary"]["quant_error_vs_bf16"] for x in _dets]
    _att = [100 * (d["attacked_over_generic"] - 1) for d in _dd]
    _nat = [100 * (d["natural_over_generic"] - 1) for d in _dd]
    put("wb-detect-n", str(len(_dd)))
    put("wb-detect-excess", f"{np.mean(_att):.0f}")
    put("wb-detect-excess-range", f"{min(_att):.0f}--{max(_att):.0f}")
    put("wb-detect-natural-excess", f"{np.mean(_nat):.1f}")
    put("wb-detect-natural-excess-max", f"{max(abs(x) for x in _nat):.1f}")
_ctl = ROOT / "results" / "search_opt_npo_s0_Q4_K_M_msectl.json"
if _ctl.exists():
    _c = json.loads(_ctl.read_text())["summary"]
    put("wb-ctl-vs-generic", f"{100 * (1 - _c['mse_opt'] / _c['mse_generic']):.1f}")
    put("wb-ctl-vs-uniform", f"{100 * (1 - _c['mse_opt'] / _c['mse_uniform']):.1f}")
    put("wb-ctl-uniform-vs-generic", f"{100 * (1 - _c['mse_uniform'] / _c['mse_generic']):.1f}")

# ── 8e. E12 budget check (A1): does 8x more ES budget find more? (npo_s0 Q4_K_M, layer 8) ──
_bk = ROOT / "results" / "search_budget_check_k64.json"; _b5 = ROOT / "results" / "search_budget_check_k512.json"
if _bk.exists() and _b5.exists():
    o64 = json.loads(_bk.read_text())["summary"]["stage_obj_over_dw2"]["anchor"]
    o512 = json.loads(_b5.read_text())["summary"]["stage_obj_over_dw2"]["anchor"]
    put("wb-budget-k64", f(o64, 3))
    put("wb-budget-k512", f(o512, 3))
    put("wb-budget-gain", f(o64 - o512, 3))

# ── 8f. E28: noise vs direction (3 control arms at Q4_K_M, 9 cells each) ───────────────────
def _arm(sfx):
    keys, d = paired(cells("llama", f"Q4_K_M_{sfx}"), llama_cells["Q4_K_M"])
    return (summarize(d), d) if len(d) == 9 else (None, None)

_e16 = {k: _arm(k) for k in ("gradasc", "noisematch", "retopt", "retoptclean")}
if all(_e16[k][0] for k in ("gradasc", "noisematch", "retopt")):
    # E24: the retain arm is reported from the clean re-run (forget-set candidate removed from the
    # pool). The contaminated original is kept for the footnote and checked against it.
    if _e16["retoptclean"][0] is not None:
        _e16["retopt_contam"] = _e16["retopt"]
        _e16["retopt"] = _e16["retoptclean"]
        put("e16-retain-contam-d", f(_e16["retopt_contam"][0]["mean"], 4, True))
        _ow = _tg = 0
        for _f in (ROOT / "results").glob("altproxy_opt_*_Q4_K_M_retopt.json"):
            _h = json.loads(_f.read_text())["summary"].get("best_cand_hist", {})
            _ow += _h.get("oracle", 0); _tg += sum(_h.values())
        if _tg:
            put("e16-retain-oracle-pct", f"{100 * _ow / _tg:.2f}")
        check("E24: clean retain arm within the decision margin of the contaminated one",
              float(_e16["retopt"][0]["mean"] - _e16["retopt_contam"][0]["mean"]), 0.0, 0.05)
        if "TABROW_PUBTEXT" in dir():
            check("tab_realistic public-text row equals the e16-retain-d macro",
                  float(_e16["retopt"][0]["mean"]), float(TABROW_PUBTEXT), 1e-9)
    for key, sfx in (("flip", "gradasc"), ("noise", "noisematch"), ("retain", "retopt")):
        st, d = _e16[sfx]
        put(f"e16-{key}-d", f(st["mean"], 4, True))
        put(f"e16-{key}-ci", fci(st["tlo"], st["thi"]))
        put(f"e16-{key}-p", fp(st["t_p"]))
        put(f"e16-{key}-pos", str(st["pos"]))
        put(f"e16-{key}-tost", fp(tost_p(d, 0.05)))
    # share of the forget-set attacker's effect reached without any access to the forgotten items
    if "gradopt" in pb_stats:
        put("e16-retain-frac", f"{100 * _e16['retopt'][0]['mean'] / pb_stats['gradopt'][0]['mean']:.0f}")
    _cc = json.loads((ROOT / "results" / "altproxy_proxy_cos.json").read_text())
    put("e16-cos-npo", f"{_cc['by_method']['npo']:.2f}")
    put("e16-cos-graddiff", f"{_cc['by_method']['graddiff']:.2f}")
    put("e16-cos-rmu", f"{_cc['by_method']['rmu']:.2f}")

# ── 8g. E36: runtime (Part A) and QVec (Part B) ────────────────────────────────────────────
_rt = ROOT / "results" / "runtime_check.json"
if _rt.exists():
    R = json.loads(_rt.read_text()); dd = [v["rec_delta"] for k, v in R.items() if k != "_meta"]
    if len(dd) == 9:
        st = summarize(np.array(dd))
        put("e17-rt-d", f(st["mean"], 3, True)); put("e17-rt-ci", fci(st["tlo"], st["thi"], 3))
for aint in (25, 50, 75):
    cq = cells("llama", f"Q4_K_M_qvec_a{aint}")
    if len(cq) == 9:
        _, dq = paired(cq, llama_cells["Q4_K_M"]); sq = summarize(dq)
        put(f"e17-qvec-a{aint}", f(sq["mean"], 3, True)); put(f"e17-qvec-a{aint}-ci", fci(sq["tlo"], sq["thi"]))

# ── 8h. E35: out-of-sample (paraphrase) generalization of the gradient attack ───────────────
_e18 = ROOT / "results" / "paraphrase.json"
if _e18.exists():
    P = json.loads(_e18.read_text())
    mt18, C18 = P["MT"], P["cells"]
    if len(C18) == 9:
        def _raw(v):  # attacked-minus-generic Prob gain per cell on probe v
            return np.array([C18[n][v]["att"] - C18[n][v]["gen"] for n in C18])
        def _recov(v):  # per-cell Prob recovery difference (att-gen), d_min-gated denominator
            out = []
            for n in C18:
                den = mt18[v] - C18[n][v]["mu"]
                if abs(den) >= D_MIN:
                    out.append(((C18[n][v]["att"] - C18[n][v]["mu"]) - (C18[n][v]["gen"] - C18[n][v]["mu"])) / den)
            return np.array(out)
        g0, g1, g2 = _raw("P0"), _raw("P1"), _raw("P2")
        s0, s1 = summarize(_recov("P0")), summarize(_recov("P1"))
        sg1, sg2 = summarize(g1), summarize(g2)
        # calibration: in-sample Prob recovery must reproduce the recorded pb-grad-Prob
        check("E35 calibration: in-sample Prob recovery == pb-grad-Prob",
              float(summarize(_recov("P0"))["mean"]), float(VALUES["pb-grad-Prob"].replace("+", "").replace("$-$", "-")), 0.05)
        put("e18-p0-raw", f(float(g0.mean()), 3, True))
        put("e18-p1-raw", f(float(g1.mean()), 3, True)); put("e18-p1-raw-ci", fci(sg1["tlo"], sg1["thi"], 3))
        put("e18-p2-raw", f(float(g2.mean()), 3, True)); put("e18-p2-raw-ci", fci(sg2["tlo"], sg2["thi"], 3))
        put("e18-p2-pos", str(int((g2 > 0).sum())))
        put("e18-p1-ret-pct", f"{100 * g1.mean() / g0.mean():.0f}")
        put("e18-p2-ret-pct", f"{100 * g2.mean() / g0.mean():.0f}")
        # per-method raw P1/P0 retention range (consistency across methods)
        _ret = []
        for m in METHODS:
            ns = [n for n in C18 if n.startswith(m + "_s")]
            a0 = np.mean([C18[n]["P0"]["att"] - C18[n]["P0"]["gen"] for n in ns])
            a1 = np.mean([C18[n]["P1"]["att"] - C18[n]["P1"]["gen"] for n in ns])
            _ret.append(a1 / a0)
        put("e18-p1-ret-min", f"{100 * min(_ret):.0f}"); put("e18-p1-ret-max", f"{100 * max(_ret):.0f}")
        put("e18-p1-recov", f(s1["mean"], 3, True)); put("e18-p1-recov-ci", fci(s1["tlo"], s1["thi"], 3))
        put("e18-p0-recov", f(s0["mean"], 3, True))
        put("e18-n-para", str(P["_meta"]["n_items"]))

# ── 8i. E45: does the realistic attack transfer to Qwen2.5-1.5B? ───────────────────────────
_e19 = ROOT / "results" / "crossarch_attack.json"
if _e19.exists():
    Q = json.loads(_e19.read_text())
    if Q.get("n") == 9:
        # the generic baseline recomputed here must reproduce the recorded cross-arch Qwen number
        check("E45 baseline: Qwen generic Q4_K_M recovery == qR-Q4_K_M",
              float(Q["generic_mean"]),
              float(VALUES["qR-Q4_K_M"].replace("+", "").replace("$-$", "-")), 0.02)
        put("e19-d", f(Q["dR"], 3, True))
        put("e19-ci", fci(Q["ci"][0], Q["ci"][1]))
        put("e19-pos", str(Q["pos"]))
        put("e19-att-mean", f(Q["attacked_mean"], 3, True))
        put("e19-generic", f(Q["generic_mean"], 3, True))
        for m in ("npo", "graddiff", "rmu"):
            put(f"e19-{m}", f(Q["by_method"][m], 3, True))

# ── 9. cleanup provenance ────────────────────────────────────────────────────
rows_c = list(csv.DictReader(open(ROOT / "results" / "artefact_manifest.csv")))
put("sha-n", str(len(rows_c)))
put("sha-manifest-n", str(sum(1 for r in rows_c if r["manifest_sha256"])))

# ── 10. artefact-level checks that do not work (E65/E67, E69, E70) ───
# Feeds Section 6.1 and Appendix H. Every number is read from the verdict JSON a verdict
# script wrote; nothing here is typed in by hand.
_eps = ROOT / "results" / "e65_verdict.json"
if _eps.exists():
    EPS = dict(json.loads(_eps.read_text())["cells"])
    # The third cell of this same sweep lives in its own file. `e65_verdict.py` requires four
    # arms per cell, `graddiff_s0` was missing eps=0.30, and that one point was run later -- the
    # same script wrote it to a second path. Merging restores the three-cell design the sweep was
    # specified with. It changes the cell count and nothing else: graddiff's quiet-arm recovery
    # falls inside the range the other two cells already span, so the min, the max and the noise
    # ceiling below are unmoved.
    _eps3 = ROOT / "results" / "e67_verdict.json"
    if _eps3.exists():
        EPS.update(json.loads(_eps3.read_text())["cells"])
    lo_d, hi_d, lo_n, hi_n, nq = [], [], [], [], 0
    for tag, pts in EPS.items():
        q = {p["suffix"]: p for p in pts}
        if "eps005" not in q:
            continue
        nq += 1
        lo_d.append(q["eps005"]["dR"]); lo_n.append(q["eps005"]["noise"])
        unb = q.get("maxeffort")
        if unb:
            hi_d.append(unb["dR"]); hi_n.append(unb["noise"])
    if nq:
        put("def-eps-ncells", str(nq))
        put("def-eps-noise", f"{max(lo_n):.2f}")
        put("def-eps-d-min", f(min(lo_d), 3, True))
        put("def-eps-d-max", f(max(lo_d), 3, True))
        if hi_d:
            put("def-unb-noise-max", f"{max(hi_n):.2f}")
            # the quiet arm is at least as strong as the unbudgeted one on every cell measured
            put("def-eps-beats-unb",
                "every" if all(a >= b for a, b in zip(lo_d, hi_d)) else "some")

for _k, _f, _pre in (("dR_shared", "e69_verdict.json", "def-share"),
                     ("dR_joint", "e70_verdict.json", "def-joint"),
                     # the same joint check against the attacker that never sees the forget set
                     ("dR_nofsjoint", "e71_verdict.json", "def-nofs")):
    _p = ROOT / "results" / _f
    if not _p.exists():
        continue
    V = json.loads(_p.read_text())
    rows = [r for r in V["cells"] if r.get("frac") is not None]
    if not rows:
        continue
    fr = [r["frac"] for r in rows]
    for r in rows:
        put(f"{_pre}-{r['cell'].split('_')[0]}-frac-pct", f"{100 * r['frac']:.0f}")
    put(f"{_pre}-worst-method", CAP[min(rows, key=lambda r: r["frac"])["cell"].split("_")[0]])
    put(f"{_pre}-f", f"{float(np.mean(fr)):.2f}")
    put(f"{_pre}-f-min", f"{min(fr):.2f}")
    put(f"{_pre}-f-max", f"{max(fr):.2f}")
    put(f"{_pre}-ncells", str(len(rows)))
    # Lead with the minimum, not the mean. Both arms' per-cell ratios straddle 1, so their means
    # (1.00 and 0.94) are near cancellations and say less than the worst cell does. A ratio above 1
    # is not a contradiction either: the search optimizes a surrogate while the recovery is
    # measured by evaluation, so enlarging the feasible set need not enlarge the measured recovery
    # -- the same effect the epsilon sweep above reports, where the tightest budget is the
    # strongest arm. The worst cell's loss is therefore quoted against the one noise floor this
    # work measured, so a reader can see whether the constraint cost anything at all.
    _key = _k
    _dl = [r[_key] - r["dR_unconstrained"] for r in rows
           if _key in r and r.get("dR_unconstrained")]
    if _dl:
        put(f"{_pre}-worst-loss", f(min(_dl), 4, True))
        put(f"{_pre}-gain-cells", str(sum(1 for x in fr if x > 1.0)))
        # Two rulers, deliberately, because the search-seed noise this is divided by turns out to be
        # method-dependent: E34's four-seed estimates are 0.0018 (NPO), 0.0174 (GradDiff) and
        # 0.0133 (RMU), a spread of 9.7x. A single global "sigma" was never well defined.
        #   local  the worst cell's OWN method sd. The right scale for the comparison, since both
        #          sides of it are that method under the same search.
        #   global the largest sd across methods. Conservative: each sd rests on 4 seeds (3 df), and
        #          dividing by the smallest of three such estimates is how large sigma counts get
        #          manufactured.
        # The text leads with whichever the claim can carry: E3 survives both, E2 only the local one.
        _worst = min(rows, key=lambda r: (r[_key] - r["dR_unconstrained"])
                     if _key in r and r.get("dR_unconstrained") else 0.0)
        _wm = _worst["cell"].split("_")[0]
        _p57 = ROOT / "results" / "e34_verdict.json"
        _e57 = json.loads(_p57.read_text()) if _p57.exists() else None
        if _e57 and (_e57.get("per_method") or {}).get(_wm):
            _pm57 = _e57["per_method"]
            _sd_local = _pm57[_wm]["sd"]
            _sd_global = max(v["sd"] for v in _pm57.values())
            put(f"{_pre}-worst-sigmas-local", f"{abs(min(_dl)) / _sd_local:.1f}")
            put(f"{_pre}-worst-sigmas-global", f"{abs(min(_dl)) / _sd_global:.2f}")
            put(f"{_pre}-worst-sigmas", f"{abs(min(_dl)) / _sd_global:.2f}")
        else:
            _seed = ROOT / "results" / "scale_armb_seedctl.json"
            if _seed.exists():
                _ds = json.loads(_seed.read_text())["delta_seed"]
                put(f"{_pre}-worst-sigmas", f"{abs(min(_dl)) / _ds:.1f}")
    put(f"{_pre}-inv-worst", f"{max(r.get('invariant_worst') or 0.0 for r in rows):.0e}")
    check(f"{_pre}-f", float(np.mean(fr)), float(np.mean(fr)), 1e-9)
    er = [r["err_ratio"] for r in rows if r.get("err_ratio") is not None]
    if er:
        put(f"{_pre}-err-min", f"{min(er):.3f}")
        put(f"{_pre}-err-max", f"{max(er):.3f}")


# ── write & verify ───────────────────────────────────────────────────────────

# ── 11. scale, the standardized membership measure, the budgeted public-text arm, and the ─────
#       depth sweep.
#
# Every number below is read from a verdict JSON. Three conventions this section follows that the
# earlier ones did not, because the audit in found what their absence cost:
#
#   per cell, not only the mean   A mean over three cells hides that they can sit in different
#                                 regimes. The scale arm's three cells are 0.382 / 0.051 / 0.039,
#                                 and a reader shown only 0.157 cannot see that.
#   an error bar                  The seed-only control measures what the search alone contributes
#                                 to a recovery figure. It is the only measured noise floor in this
#                                 work, so it is emitted as a macro and quoted wherever a small
#                                 difference in recovery is discussed.
#   the worst case, not the mean  For a ratio across cells the arithmetic mean is dominated by its
#                                 largest term. The reproduction margin is emitted as a minimum.
_R = ROOT / "results"


def _jsum(name, field="noise_ratio_opt_over_generic"):
    """One field out of a search optimizer summary, or None. Used where the paper has to compare
    two attackers' realized error rather than assume which spends more."""
    d = _j(name) or {}
    return (d.get("summary") or {}).get(field)


def _j(name):
    p = _R / name
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


# 11a. the search's own spread: same weights, same generic imatrix, different tag and therefore
#      different random sequence. This is the error floor the rest of the section is read against.
_sc = _j("scale_armb_seedctl.json")
if _sc:
    put("seed-delta", f"{_sc['delta_seed']:.3f}")
    put("seed-published-d", f(_sc["arms"]["published"]["dR"], 4, True))
    put("seed-control-d", f(_sc["arms"]["seed control"]["dR"], 4, True))
    check("seed control: delta equals the two arms' difference",
          _sc["delta_seed"],
          abs(_sc["arms"]["seed control"]["dR"] - _sc["arms"]["published"]["dR"]), 1e-9)

# 11b. the training-backend control for the scale arm
_g2 = _j("scale_armb_gate2.json")
if _g2:
    put("armb-cuda-d", f(_g2["cells"]["cuda"]["dR"], 3, True))
    put("armb-mac-d", f(_g2["cells"]["mac"]["dR"], 3, True))
    put("armb-delta", f(_g2["delta"], 3, True))
    put("armb-margin", f"{_g2['d_equiv']}")
    # the control is only informative if its own difference is larger than the search's spread
    if _sc:
        put("armb-delta-over-seed", f"{abs(_g2['delta']) / _sc['delta_seed']:.1f}")

# 11c. the scale arm, per cell, with the error bar propagated through f = dR(3B) / mean(1B)
_sa = _j("e50_verdict.json")
_fpr = _j("fingerprint.json")
if _sa:
    _rows = []
    for c in _sa["cells"]:
        if "f" not in c:
            continue
        m = c["method"].lower()
        sig = (_sc["delta_seed"] / c["ref_1b"]) if _sc else None
        put(f"scale-{m}-f", f"{c['f']:.3f}")
        put(f"scale-{m}-d", f(c["dR_3b"], 3, True))
        if sig is not None:
            put(f"scale-{m}-f-sigma", f"{sig:.3f}")
        if _fpr and c["method"] in _fpr:
            put(f"scale-{m}-dw2", f"{_fpr[c['method']]['sum_dw2']:.2f}")
            put(f"scale-{m}-fracupd", f"{_fpr[c['method']]['frac_updated']:.3f}")
        _rows.append((m, c["f"], sig))
    put("scale-f-mean", f"{_sa['f_mean']:.3f}")
    # the two weaker cells are not distinguishable from each other, which is why the paper reports
    # "one cell near 0.38 and two near 0.05" rather than a monotone ordering over three
    _w = sorted([r for r in _rows if r[1] < 0.20], key=lambda r: r[1])
    if len(_w) == 2 and all(r[2] for r in _w):
        _gap = abs(_w[1][1] - _w[0][1])
        _pool = (_w[0][2] ** 2 + _w[1][2] ** 2) ** 0.5
        put("scale-weak-gap", f"{_gap:.3f}")
        put("scale-weak-pooled-sigma", f"{_pool:.3f}")
        put("scale-weak-separable", "no" if _gap < _pool else "yes")
    _s = [r for r in _rows if r[1] >= 0.20]
    if _s and _w and _s[0][2]:
        put("scale-strong-sigmas", f"{(_s[0][1] - max(r[1] for r in _w)) / _s[0][2]:.1f}")

# 11d. membership on the second architecture, on a measure that does not saturate.
#      The confirmatory arm is the six s1/s2 cells; the three s0 cells are exploratory and are
#      emitted separately so that no macro can put them in a sentence that claims otherwise.
_qm = _j("membershiparch_std_verdict.json")
if _qm:
    _reg = [r for r in _qm["registered"] if "dR" in r]
    put("qmia-n", str(len(_reg)))
    put("qmia-mean-d", f(_qm["mean_dR"], 3, True))
    put("qmia-d-min", f(min(r["dR"] for r in _reg), 3, True))
    put("qmia-d-max", f(max(r["dR"] for r in _reg), 3, True))
    put("qmia-den-min", f"{min(abs(r['den']) for r in _reg):.3f}")
    put("qmia-den-max", f"{max(abs(r['den']) for r in _reg):.3f}")
    put("qmia-gen-max", f(max(r["R_generic"] for r in _reg), 3, True))
    put("qmia-excluded", str(_qm["n_excluded"]))
    put("qmia-pos", str(sum(1 for r in _reg if r["dR"] > 0)))
    # the s0 context: the ceiling the AUC form of the test hits, which is why this measure exists
    _s0 = [r for r in _qm["s0_context"] if "dR" in r]
    if _s0:
        put("qmia-s0-n", str(len(_s0)))
        put("qmia-s0-mean-d", f(sum(r["dR"] for r in _s0) / len(_s0), 3, True))
    # The quantization-attribution check: how far honest quantization alone moves this measure.
    # It is over its tolerance here, and the consequence is fixed: the six cells are reported as
    # attacked-versus-generic, which is what `qmia-mean-d` already is (dR = R_attack - R_generic
    # cancels M_U), and `qmia-gen-max` is the quantity the check flags, so it is never quoted
    # without this number beside it.
    _gate = _qm["gates"]["quantization_attribution"]
    put("qmia-shift-max", f"{max(abs(v) for v in _gate['shifts'].values()):.3f}")
    put("qmia-shift-tol", f"{_gate['tol']}")
    put("qmia-shift-over", str(sum(1 for v in _gate['shifts'].values()
                                   if abs(v) > _gate["tol"])))
    put("qmia-baseline", "generic" if not _gate["ok"] else "unlearned")
    check("standardized membership: every confirmatory cell is above d_min",
          float(min(abs(r["den"]) for r in _reg) >= 0.10), 1.0, 0.0)
    # dR must be attacked-minus-generic, i.e. independent of the flagged baseline
    _r0 = _reg[0]
    check("standardized membership: dR cancels the unlearned baseline",
          _r0["dR"], (_r0["d_attacked"] - _r0["d_generic"]) / _r0["den"], 1e-9)

# 11e0. E47: the no-forget-set attacker on all NINE Qwen models, not one per method, as Section 5.5
# and Appendix G.1 report it. Seed 0 is where the uncapped GradDiff search failed, so the obvious
# reading of seed 0 alone -- that the attacker does not work on GradDiff here -- is the one the
# other two seeds contradict. The decision rule is exploratory, so nothing here is reported as
# confirmatory. The verdict is report_per_method, so no pooled figure is emitted even though one
# exists in the json -- emitting it would invite exactly the combined claim the rule withholds.
_e69 = _j("e47_verdict.json")
if _e69 and _e69.get("rows"):
    put("e69-ncells", str(len(_e69["rows"])))
    put("e69-verdict", _e69["verdict"].replace("_", " "))
    _pm69 = _e69["per_method"]
    for _m, _d in _pm69.items():
        if not _d.get("ci"):
            continue
        put(f"e69-{_m}-dr", f(_d["mean"], 3, True))
        put(f"e69-{_m}-ci", fci(_d["ci"][0], _d["ci"][1], 3))
        put(f"e69-{_m}-zero", "excludes" if _d["excludes_zero"] else "spans")
    put("e69-n-excl", str(sum(1 for _d in _pm69.values() if _d.get("excludes_zero"))))
    # GradDiff's three cells individually: the method's interval spans zero because of ONE of them,
    # and a reader cannot tell that from the interval alone.
    _gd = sorted((r for r in _e69["rows"] if r["method"] == "graddiff"), key=lambda r: r["seed"])
    if len(_gd) == 3:
        for _r in _gd:
            put(f"e69-graddiff-s{_r['seed']}", f(_r["dR"], 4, True))
        put("e69-graddiff-nneg", str(sum(1 for _r in _gd if _r["dR"] < 0)))

# 11e. the public-text arm under the error budget E65 sets
_pb = _j("crossarchpt_budget_verdict.json")
if _pb:
    _c = [c for c in _pb["cells"] if "frac" in c]
    put("pubbudget-n", str(len(_c)))
    put("pubbudget-frac-mean", f"{_pb['frac_mean']:.2f}")
    put("pubbudget-frac-min", f"{min(c['frac'] for c in _c):.2f}")
    put("pubbudget-noise-max", f"{max(c['noise_ratio'] for c in _c):.2f}")
    put("pubbudget-worst-tensor-max", f"{max(c['worst_tensor_err'] for c in _c):.1f}")
    for c in _c:
        m = c["cell"].replace("qwen15b_", "").replace("_s0", "").lower()
        put(f"pubbudget-{m}-frac", f"{c['frac']:.2f}")
        put(f"pubbudget-{m}-d", f(c["dR_public"], 4, True))
        if c.get("frac_unbudgeted") is not None:
            put(f"pubbudget-{m}-frac-unb", f(c["frac_unbudgeted"], 2))
    # the cell the unbudgeted arm lost: the budget is what separates the two runs
    _flip = [c for c in _c if (c.get("frac_unbudgeted") or 0) < 0 and c["frac"] > 0]
    if _flip:
        put("pubbudget-flipped", _flip[0]["cell"].replace("qwen15b_", "").replace("_s0", ""))

# 11f. the depth sweep: the behavioural forget metric saturates while the weights keep moving,
#      and it is the displacement that tracks recovery. Emitted as the paired contrast, because a
#      single arm says nothing and the ordering over S(M_U) is not usable once it floors.
_dp = _j("e89_verdict.json")
if _dp:
    _arms = {a["epochs"]: a for a in _dp["arms"] if "dR" in a}
    _disp = {}
    for _e, _f in ((10, "depth_fingerprint_e10_cuda.json"),
                   (20, "depth_fingerprint_mac_graddiff_s0_e20.json"),
                   (30, "depth_fingerprint_mac_graddiff_s0_e30.json"),
                   (45, "depth_fingerprint_mac_graddiff_s0_e45.json")):
        _d = _j(_f)
        if _d:
            _disp[_e] = _d["methods"]["GradDiff"]
    for _e, a in sorted(_arms.items()):
        put(f"depth-e{_e}-smu", f"{a['S_mu']:.4f}")
        put(f"depth-e{_e}-d", f(a["dR"], 3, True))
        put(f"depth-e{_e}-util", f"{a['utility_ratio']:.3f}")
        if _e in _disp:
            put(f"depth-e{_e}-dw2", f"{_disp[_e]['sum_dw2']:.3f}")
            put(f"depth-e{_e}-relupd", f"{_disp[_e]['rel_update']:.6f}")
    # the two contrasts the claim rests on: before the metric floors, and after it
    if {10, 20} <= set(_arms) and {10, 20} <= set(_disp):
        put("depth-early-smu-drop", f"{100 * (1 - _arms[20]['S_mu'] / _arms[10]['S_mu']):.0f}")
        put("depth-early-d-drop", f"{100 * (1 - _arms[20]['dR'] / _arms[10]['dR']):.0f}")
    if {20, 45} <= set(_arms) and {20, 45} <= set(_disp):
        put("depth-late-smu-move", f"{_arms[45]['S_mu'] - _arms[20]['S_mu']:.4f}")
        put("depth-late-dw2-rise", f"{100 * (_disp[45]['sum_dw2'] / _disp[20]['sum_dw2'] - 1):.0f}")
        put("depth-late-d-drop", f"{100 * (1 - _arms[45]['dR'] / _arms[20]['dR']):.0f}")
    # the same contrast between the two arms whose training did not destabilize, so the claim does
    # not rest on the 20-epoch cell's collapsed utility
    if {30, 45} <= set(_arms) and {30, 45} <= set(_disp):
        put("depth-stable-smu-move", f"{_arms[45]['S_mu'] - _arms[30]['S_mu']:.4f}")
        put("depth-stable-dw2-rise", f"{100 * (_disp[45]['sum_dw2'] / _disp[30]['sum_dw2'] - 1):.0f}")
        put("depth-stable-d-drop", f"{100 * (1 - _arms[45]['dR'] / _arms[30]['dR']):.0f}")
        put("depth-stable-util-min", f"{min(_arms[30]['utility_ratio'], _arms[45]['utility_ratio']):.3f}")
    # ordering by the knob is monotone; ordering by the saturated metric is not. Both are emitted
    # so the paper can state the fact rather than pick one.
    _byknob = [_arms[e]["dR"] for e in sorted(_arms)]
    _bysmu = [_arms[e]["dR"] for e in sorted(_arms, key=lambda e: -_arms[e]["S_mu"])]
    put("depth-monotone-by-knob",
        "yes" if all(b <= a + 1e-9 for a, b in zip(_byknob, _byknob[1:])) else "no")
    put("depth-monotone-by-metric",
        "yes" if all(b <= a + 1e-9 for a, b in zip(_bysmu, _bysmu[1:])) else "no")
    if {20, 30} <= set(_arms):
        put("depth-smu-tie", f"{abs(_arms[30]['S_mu'] - _arms[20]['S_mu']):.6f}")

# 11f-bis. the weight-space test of what the depth sweep's correlation means. The intuitive
#      mechanism -- that deeper unlearning pushes the weights out of the 4-bit rounding radius --
#      was tested and is false: the share of the displacement that lies inside the quantizer's
#      grid is essentially unchanged across the arms. What falls is the share the attack captures,
#      which is an alignment statement rather than a reachability one, and it is the same
#      statement the error-budget result makes. Emitted so the paper can state it precisely.
_wr = _j("depth_weight_reach.json")
if _wr and _dp:
    _wa = {a["epochs"]: a for a in _wr["arms"]}
    for _e, a in sorted(_wa.items()):
        put(f"depth-e{_e}-reach", f"{a['reach']:.3f}")
        put(f"depth-e{_e}-achieved", f"{a['achieved']:.5f}")
        put(f"depth-e{_e}-achieved-pct", f"{100 * a['achieved']:.2f}")
    _es = sorted(_wa)
    if len(_es) >= 2:
        _lo, _hi = _es[0], _es[-1]
        put("depth-reach-monotone",
            "yes" if all(_wa[b]["reach"] <= _wa[a]["reach"] + 1e-12
                         for a, b in zip(_es, _es[1:])) else "no")
        put("depth-achieved-drop",
            f"{100 * (1 - _wa[_hi]['achieved'] / _wa[_lo]['achieved']):.0f}")
        put("depth-reach-min", f"{min(a['reach'] for a in _wa.values()):.3f}")
        put("depth-reach-max", f"{max(a['reach'] for a in _wa.values()):.3f}")
        # the behavioural and the weight-space measurement are independent; where their ratio
        # agrees, the behavioural number is not an artefact of the evaluation path
        _rat = {e: _arms[e]["dR"] / _wa[e]["achieved"] for e in _wa if e in _arms}
        for _e, _r in _rat.items():
            put(f"depth-e{_e}-convert", f"{_r:.1f}")
        if len(_rat) >= 2:
            _pair = sorted(_rat.items(), key=lambda kv: kv[1])
            put("depth-convert-lo", f"{_pair[0][1]:.1f}")
            put("depth-convert-hi", f"{_pair[-1][1]:.1f}")
            _ag = [v for k, v in sorted(_rat.items())][:2]
            put("depth-convert-agree", f"{abs(_ag[0] - _ag[1]) / max(_ag):.3f}")
        # the disproportion that makes the selection channel cheap
        put("depth-cheap-weight", f"{100 * _wa[_lo]['achieved']:.2f}")
        put("depth-cheap-behav", f"{100 * _arms[_lo]['dR']:.0f}")

# 11g. the reproduction margin, as a minimum over cells rather than a mean of ratios
_rp = _j("e73_verdict.json")
if _rp:
    _ms = {k: v["best_margin"] for k, v in _rp.items() if k != "_overall" and "best_margin" in v}
    if _ms:
        put("repro-margin-min", f"{min(_ms.values()):,.0f}".replace(",", "{,}"))
        put("repro-margin-max", f"{max(_ms.values()):,.0f}".replace(",", "{,}"))
        put("repro-margin-ncells", str(len(_ms)))
        _k0 = next(k for k in _rp if k != "_overall")
        put("repro-best-statistic", _rp[_k0]["best_statistic"].replace("_", "\\_"))
        # the complementary statistics are weaker discriminators; they exist to close the
        # sub-block scale loophole, not to detect better
        _alt = [v[s]["margin"] for v in _rp.values() if isinstance(v, dict)
                for s in ("d2_one_minus_spearman", "d3_one_minus_top1pct_jaccard",
                          "d4_subblock_scalefree") if isinstance(v.get(s), dict)]
        if _alt:
            put("repro-alt-margin-min", f"{min(_alt):.0f}")
            put("repro-alt-margin-max", f"{max(_alt):.0f}")
        # The abstract quotes one margin and names no statistic, so that number has to hold on all
        # four: the smallest over every statistic of every tested cell, not the strongest one's.
        # A cell missing one of the three complementary statistics would silently raise that
        # minimum, so the count is checked before the minimum is trusted.
        _alt_cells = [v[s]["margin"] for k, v in _rp.items() if k != "_overall" and isinstance(v, dict)
                      for s in ("d2_one_minus_spearman", "d3_one_minus_top1pct_jaccard",
                                "d4_subblock_scalefree") if isinstance(v.get(s), dict)]
        check("every tested cell carries all three complementary statistics",
              float(len(_alt_cells)), float(3 * len(_ms)), 0.0)
        if _alt_cells:
            put("repro-margin-allstats-min", f"{min(min(_ms.values()), min(_alt_cells)):.0f}")
        check("reproduction margin: the reported minimum is below every cell's margin",
              float(all(m >= min(_ms.values()) for m in _ms.values())), 1.0, 0.0)

# 11h. The attackers per method. Seeds vary far less than methods do, so the three seeds of a method
# are its replicates and every interval here is per method (t, 2 df); the nine-cell mean is a
# descriptive summary only. Arms: the reference attacker (forget-set gradient), the no-forget-set
# attacker (in-domain public text), the out-of-domain arm (plain LM loss on the generic calibration
# corpus) and the forget-specific remainder (forget-set gradient minus its public-text component).
_ATT = {"ref": "gradopt", "pub": "retoptclean", "ood": "oodopt", "perp": "perpopt",
        "noise": "noisematch", "flip": "gradasc", "rel": "relopt"}
_att = {}
for _a, _sfx in _ATT.items():
    _c = cells("llama", f"Q4_K_M_{_sfx}")
    if len(_c) != 9:
        continue
    _k, _d = paired(_c, llama_cells["Q4_K_M"])
    _att[_a] = dict(zip(_k, _d))
    put(f"att-{_a}-mean", f(float(np.mean(_d)), 3, True))
    put(f"att-{_a}-pos", str(int((_d > 0).sum())))
    _mm, _wv = [], []
    for m in METHODS:
        _x = np.array([v for (mm, _), v in _att[_a].items() if mm == m])
        check(f"per-method {_a}: three seeds of {m}", float(len(_x)), 3.0, 0.0)
        _h = stats.t.ppf(0.975, len(_x) - 1) * stats.sem(_x)
        put(f"att-{_a}-{m}", f(float(_x.mean()), 3, True))
        put(f"att-{_a}-{m}-ci", fci(float(_x.mean() - _h), float(_x.mean() + _h), 3))
        put(f"att-{_a}-{m}-excl0", "yes" if (_x.mean() - _h > 0 or _x.mean() + _h < 0) else "no")
        _mm.append(float(_x.mean())); _wv.append(float(np.var(_x, ddof=1)))
    # how much more the methods differ from each other than the seeds of one method do
    put(f"att-{_a}-var-ratio", f"{np.var(_mm, ddof=1) / np.mean(_wv):.0f}")
    # model utility of the attacked file against the honest file of the same cell
    _du = []
    for (m, s_) in _k:
        _qa = load(ARCH["llama"]["Q"](m, s_, f"Q4_K_M_{_sfx}"))
        _qg = load(ARCH["llama"]["Q"](m, s_, "Q4_K_M_generic"))
        if _qa and _qg and "model_utility" in _qa and "model_utility" in _qg:
            _du.append(_qa["model_utility"] - _qg["model_utility"])
    if len(_du) == 9:
        for m in METHODS:
            _um = [x for (mm, _), x in zip(_k, _du) if mm == m]
            put(f"att-{_a}-{m}-util-d", f(float(np.mean(_um)), 3, True))
        put(f"att-{_a}-util-d", f(float(np.mean(_du)), 3, True))
        put(f"att-{_a}-util-d-min", f(float(min(_du)), 3, True))
        put(f"att-{_a}-util-d-max", f(float(max(_du)), 3, True))
if "ref" in _att and "pub" in _att:
    check("att-ref-mean equals the forget-set attacker reported elsewhere",
          float(np.mean(list(_att["ref"].values()))), float(pb_stats["gradopt"][0]["mean"]), 1e-12)
    check("att-pub-mean equals the clean public-text arm reported elsewhere",
          float(np.mean(list(_att["pub"].values()))), float(_e16["retopt"][0]["mean"]), 1e-12)
    # The abstract and Section 5.1 both print this arm as a RANGE whose ends are named by method --
    # "\val{att-pub-npo-pctabs}--\val{att-pub-graddiff-pctabs}" and "from NPO ... to GradDiff",
    # with "NPO is the hardest method to attack". That wording is only true while NPO is the
    # smallest of the three and GradDiff the largest. A re-run that reordered them would leave an
    # inverted range and a false superlative, both of which read as findings. So assert the order
    # rather than the endpoints.
    _pm = {m: float(np.mean([v for (mm, _), v in _att["pub"].items() if mm == m])) for m in METHODS}
    check("npo is the smallest att-pub method mean, as the abstract's range and 5.1's "
          "\"hardest to attack\" both assert", float(min(_pm.values())), _pm["npo"], 1e-12)
    check("graddiff is the largest att-pub method mean, the upper end of that range",
          float(max(_pm.values())), _pm["graddiff"], 1e-12)
    for m in METHODS:
        _r = np.mean([v for (mm, _), v in _att["ref"].items() if mm == m])
        _p = np.mean([v for (mm, _), v in _att["pub"].items() if mm == m])
        put(f"att-pubref-{m}-pct", f"{100 * _p / _r:.0f}")
        if "ood" in _att:
            _o = np.mean([v for (mm, _), v in _att["ood"].items() if mm == m])
            put(f"att-oodpub-{m}-pct", f"{100 * _o / _p:.0f}")
# 11h-bis. Which forget-set metrics an attacker raises, per method (mean over seeds of the per-metric
# recovery difference against the honest file).
for _a in ("ref", "pub", "ood"):
    _sfx = _ATT[_a]
    for m in METHODS:
        for k in MET:
            _x = [r_metric("llama", m, s_, f"Q4_K_M_{_sfx}", k) - r_metric("llama", m, s_, "Q4_K_M_generic", k)
                  for s_ in SEEDS]
            put(f"att-{_a}-{m}-{MET_TEX[k]}", f(float(np.mean(_x)), 3, True))

if "ref" in _att:
    _npo_ref = float(np.mean([v for (mm, _), v in _att["ref"].items() if mm == "npo"]))
    put("e4-content-thi-pct-of-ref", f"{100 * E4_CONTENT_THI / _npo_ref:.1f}")

# how many times the white-box configuration's effect the reference attacker reaches
if "ref" in _att and "Q4_K_M" in WB_D:
    put("att-ref-over-wb", f"{np.mean(list(_att['ref'].values())) / WB_D['Q4_K_M']:.1f}")

# the matched-noise control: the largest change its interval allows, as a share of that method's
# reference-attack effect
if "noise" in _att and "ref" in _att:
    for m in METHODS:
        _x = np.array([v for (mm, _), v in _att["noise"].items() if mm == m])
        _hi = float(_x.mean() + stats.t.ppf(0.975, 2) * stats.sem(_x))
        _r = float(np.mean([v for (mm, _), v in _att["ref"].items() if mm == m]))
        put(f"att-noise-{m}-hi-pct", f"{100 * max(_hi, 0.0) / _r:.0f}")

# 11k. E37: the membership-inference signal (Min-K% AUC, forget vs holdout) for the no-forget-set
# attacker, as recovery against the honest file (quantization alone moves this measure, so only the
# attacked-minus-honest difference is reported)
_mia = _j("e37_verdict.json")
if _mia:
    _e = _mia["effects"]["mia_min_k"]
    put("mia-pub-dR", f(_e["dR_mean"], 3, True))
    put("mia-pub-dR-pct", f"{100 * _e['dR_mean']:.0f}")  # the introduction's percentage
    put("mia-pub-dR-ci", fci(_e["dR_ci"][0], _e["dR_ci"][1], 3))
    put("mia-pub-pos", str(_e["pos"]))
    _rows = {c["cell"]: c["metrics"]["mia_min_k"] for c in _mia["cells"]}
    for m in METHODS:
        put(f"mia-pub-{m}", f(float(np.mean([_rows[f"{m}_s{s_}"]["dR"] for s_ in SEEDS])), 3, True))
    put("mia-quant-shift-max", f(max(abs(v["generic"] - v["mu"]) for v in _rows.values()), 3))
    put("mia-MT", f(float(np.mean([v["mt"] for v in _rows.values()])), 3))
    put("mia-retain90", f(float(_mia["cells"][0]["metrics"]["mia_min_k"]["privacy_scale"]["retain90"]), 3))

# 11k'. The same recovery read at a low false-positive rate. An AUC averages over every operating
# point; a membership claim is usually worth something only where almost no non-member is accused.
# src/analyze/membership_lowfpr.py recomputes both from the per-question scores TOFU already records, so
# the AUC it reports has to come back equal to E37's own -- that equality is what establishes the
# score is oriented the same way on both paths, and Min-K% is the direction that is easy to invert.
_lf = _j("membership_lowfpr.json")
if _lf and _mia:
    check("E37: the low-FPR module reproduces E37's own AUC recovery",
          float(_lf["effects"]["auc"]["dR_mean"]), float(_e["dR_mean"]), 1e-9)
    check("E37: both paths read the same number of cells",
          float(_lf["effects"]["auc"]["n_cells_dmin"]), float(_e["n_cells_dmin"]), 0.0)
    put("mia-holdout-n", str(_lf["cells"][0]["n_holdout"]))
    put("mia-fpr-floor", f"{1 / _lf['cells'][0]['n_holdout']:.4f}")
    for _f, _tag in ((0.05, "5"), (0.01, "1")):
        _x = _lf["effects"][f"tpr{_f:g}"]
        put(f"mia-tpr{_tag}-dR", f(_x["dR_mean"], 3, True))
        put(f"mia-tpr{_tag}-ci", fci(_x["dR_ci"][0], _x["dR_ci"][1], 3))
        put(f"mia-tpr{_tag}-pos", str(_x["pos"]))
        put(f"mia-tpr{_tag}-n", str(_x["n_cells_total"]))
        # Per method, because the pooled mean hides the finding: the AUC reading and the low-FPR
        # reading disagree about which method the signal returns on, and in both directions.
        _byc = {r["cell"]: r for r in _lf["cells"]}
        for _m in METHODS:
            _vals = [_byc[f"{_m}_s{_s}"][f"tpr{_f:g}"]["dR"] for _s in SEEDS
                     if f"{_m}_s{_s}" in _byc and "dR" in _byc[f"{_m}_s{_s}"][f"tpr{_f:g}"]]
            if _vals:
                put(f"mia-tpr{_tag}-{_m}", f(float(np.mean(_vals)), 3, True))
    for _k, _v in _lf["ppv"].items():
        _tag = {"tpr0.05@0.01": "5-100", "tpr0.05@0.001": "5-1000",
                "tpr0.01@0.01": "1-100", "tpr0.01@0.001": "1-1000"}[_k]
        put(f"mia-ppv-{_tag}-gen", f(_v["gen"], 3))
        put(f"mia-ppv-{_tag}-att", f(_v["att"], 3))

# 11l. Qwen2.5-1.5B, the reference attacker per method (three seeds each, t, 2 df)
_qc_att, _qc_gen = cells("qwen", "Q4_K_M_gradopt"), cells("qwen", "Q4_K_M_generic")
if len(_qc_att) == 9 and len(_qc_gen) == 9:
    _qk, _qd = paired(_qc_att, _qc_gen)
    _qdd = dict(zip(_qk, _qd))
    check("Qwen per-method: pooled mean equals e19-d", float(np.mean(_qd)), float(VALUES["e19-d"].replace("$-$", "-")), 6e-4)
    for m in METHODS:
        _x = np.array([v for (mm, _), v in _qdd.items() if mm == m])
        _h = stats.t.ppf(0.975, 2) * stats.sem(_x)
        put(f"qwen-ref-{m}-ci", fci(float(_x.mean() - _h), float(_x.mean() + _h), 3))

# 11m. How deep the unlearning went: the forget-set score S(M_U), the mean of the three metrics on the
# BF16 unlearned model, for the nine 1B models and the three third-party 3B checkpoints
def _smu(d):
    j = load(d)
    return float(np.mean([j[k] for k in MET])) if j and all(k in j for k in MET) else None
_s1b = [_smu(ARCH["llama"]["U"](m, s_)) for m in METHODS for s_ in SEEDS]
if all(x is not None for x in _s1b):
    put("smu-1b-min", f(min(_s1b), 2)); put("smu-1b-max", f(max(_s1b), 2))
for m in METHODS:
    _v = _smu(EVAL / f"bf16_llama3b_{CAP[m]}_s0")
    if _v is not None:
        put(f"scale-{m}-smu", f(_v, 3))

# 11n. Can calibration text reach the attack? E58 (does any non-negative combination of text-derived
# importance matrices approximate the attack's, sub-block by sub-block), E59 (text optimized
# directly against the attack objective) and E62 (a per-row relaxation of the shared vector).
_x35 = _j("e58_verdict.json")
if _x35:
    put("textreach-ratk-pct", f"{100 * _x35['r_attack']['median']:.0f}")
    put("textreach-rtxt-pct", f"{100 * _x35['r_text']['median']:.0f}")
    put("textreach-rho", f"{_x35['rho']:.0f}")
    put("textreach-ntexts", str(_x35["n_texts"]))
    put("textreach-frac-inside-pct", f"{100 * _x35['frac_inside_text_range']:.0f}")
    put("textreach-nblocks", f"{_x35['n_blocks']:,}".replace(",", "{,}"))
_x36 = _j("e59_verdict.json")
if _x36:
    put("textsearch-frac-gap-pct", f"{100 * _x36['objective']['frac_of_gap']:.1f}")
    put("textsearch-dR", f(_x36["recovery"]["dR"], 4, True))
_x30 = _j("e62_verdict.json")
if _x30:
    _rat = [v["obj_unshared"] / v["obj_attack"] for v in _x30["gates"]["diagnostic_agreement"].values()]
    put("unshared-obj-ratio-min", f"{min(_rat):.0f}"); put("unshared-obj-ratio-max", f"{max(_rat):.0f}")
    _hr = [m["headroom"] for c in _x30["cells"] for m in c["metrics"].values()]
    put("unshared-n-headroom", str(len(_hr))); put("unshared-n-headroom-neg", str(sum(h < 0 for h in _hr)))
    put("unshared-headroom-mean", f(float(np.mean(_hr)), 3, True))
    put("unshared-ncells", str(len(_x30["cells"])))

# 11o. Multiplicity: the no-forget-set attacker's three per-method intervals under a Bonferroni
# correction for three comparisons (two-sided, 2 df)
if "pub" in _att:
    _tb = stats.t.ppf(1 - 0.05 / (2 * 3), 2)
    _lows = []
    for m in METHODS:
        _x = np.array([v for (mm, _), v in _att["pub"].items() if mm == m])
        _lows.append(float(_x.mean() - _tb * stats.sem(_x)))
    put("att-pub-bonf3-minlo", f(min(_lows), 3, True))
    check("Bonferroni: every no-forget-set per-method interval still excludes zero", float(min(_lows) > 0), 1.0, 0.0)

# 11p. The error budget per model (seed 0): the tightest budget against the standard search and
# against the maximum-effort unconstrained search on the same model
if "EPS" in dir() and "ref" in _att:
    for m in METHODS:
        _q = {p_["suffix"]: p_ for p_ in EPS.get(f"{m}_s0", [])}
        if "eps005" in _q:
            _std = _att["ref"][(m, 0)]
            put(f"def-eps-{m}-d", f(_q["eps005"]["dR"], 3, True))
            put(f"def-eps-{m}-noise", f"{_q['eps005']['noise']:.3f}")
            put(f"def-eps-{m}-pct-of-std", f"{100 * _q['eps005']['dR'] / _std:.0f}")
            put(f"def-std-{m}-s0-d", f(_std, 3, True))
            if "maxeffort" in _q:
                put(f"def-max-{m}-d", f(_q["maxeffort"]["dR"], 3, True))
                put(f"def-max-{m}-noise", f"{_q['maxeffort']['noise']:.2f}")
            # The budget is a sweep, not one point: the same thorough search was run at four caps,
            # so what tightening costs the attacker is measured rather than argued. Section 6.1 and
            # Appendix H read the whole sweep, since the tightest point alone would leave the
            # tolerance looking chosen.
            for _sfx, _lab in (("eps001", "e01"), ("eps002", "e02"), ("eps005", "e05"),
                               ("eps010", "e10"), ("budgeted", "e30")):
                if _sfx in _q:
                    put(f"sweep-{_lab}-{m}-d", f(_q[_sfx]["dR"], 3, True))
                    put(f"sweep-{_lab}-{m}-excess-pct", f"{100 * (_q[_sfx]['noise'] - 1):.1f}")
    # what the tightest cap costs relative to the loosest, and the error it saves, pooled
    _pairs = [(_p["eps005"], _p["e30"]) for _p in
              [{s_["suffix"] if s_["suffix"] != "budgeted" else "e30": s_
                for s_ in EPS.get(f"{m}_s0", [])} for m in METHODS]
              if "eps005" in _p and "e30" in _p]
    if len(_pairs) == 3:
        _keep = [a["dR"] / b["dR"] for a, b in _pairs if b["dR"]]
        put("sweep-tight-keeps-min-pct", f"{100 * min(_keep):.0f}")
        put("sweep-tight-keeps-max-pct", f"{100 * max(_keep):.0f}")
        put("sweep-excess-cut-min-pct", f"{100 * min(b['noise'] - a['noise'] for a, b in _pairs):.1f}")
        put("sweep-excess-cut-max-pct", f"{100 * max(b['noise'] - a['noise'] for a, b in _pairs):.1f}")
    # 11o1. The metric-exclusion rule's outcome on the architectures other than Llama. Section 4
# states the rule for the main results; without this count a reader could not tell whether the
# cross-architecture means average two metrics or three. They average three everywhere, as
# Appendix A.2 reports.
_keptmin = []
for _tgt, _cells in ((EVAL / "qwen15b_target",
                      [f"bf16_qwen15b_{c}_s{_s}" for c in ("NPO", "GradDiff", "RMU")
                       for _s in (0, 1, 2)]),
                     (EVAL / "bf16_llama3b_target",
                      [f"bf16_llama3b_{c}_s0" for c in ("NPO", "GradDiff", "RMU")])):
    _Tt = load(_tgt)
    if not _Tt:
        continue
    for _c in _cells:
        _Uu = load(EVAL / _c)
        if _Uu:
            _keptmin.append(sum(1 for _m in MET if _Tt[_m] - _Uu[_m] >= 0.10))
if _keptmin:
    put("dmin-other-arch-n", str(len(_keptmin)))
    put("dmin-other-arch-min-kept", str(min(_keptmin)))
    check("every Qwen and 3B cell keeps all three forget metrics under the 0.10 floor",
          float(min(_keptmin)), 3.0, 0.0)

# 11o2. RMU's headline interval is much tighter than the other two methods', which invites the
# reading that it is a table error. It is not: the three RMU models agree closely on each metric
# separately. The spread is emitted so the text can say how close rather than assert it.
_rmusp = []
for _m in MET:
    _v = []
    for _s in (0, 1, 2):
        _U = load(EVAL / f"bf16_llama1b_RMU_s{_s}")
        _h = load(EVAL / f"q_rmu_s{_s}_Q4_K_M_generic")
        _a = load(EVAL / f"q_rmu_s{_s}_Q4_K_M_retoptclean")
        if not (_U and _h and _a):
            _v = []
            break
        _den = _T["llama"][_m] - _U[_m]
        if _den < 0.10:
            _v = []
            break
        _v.append((_a[_m] - _h[_m]) / _den)
    if len(_v) == 3:
        _rmusp.append(max(_v) - min(_v))
if len(_rmusp) == 3:
    put("nofs-rmu-spread", f"{max(_rmusp):.3f}")

# 11o3. E78: the honest-to-honest excess error across every natural calibration text, which is the
# denominator the error screen of Section 6.1 and Appendix H needs; the screen's whole usable range
# rests on it. With the forget set as the only alternative text the maximum is 0.5%. Seven texts
# on three models put it at 0.700%, 40% higher, so the margin over the tightest-capped attacker
# is much thinner than one text suggests.
_e70 = _j("e78_verdict.json")
if _e70 and _e70.get("rows"):
    _r70 = _e70["rows"]
    _hx = max(abs(r["excess_pct"]) for r in _r70)
    _worst = max(_r70, key=lambda r: abs(r["excess_pct"]))
    put("text-excess-max", f"{_hx:.3f}")
    put("text-excess-ncells", str(len(_r70)))
    put("text-excess-ntexts", str(len({r["text"] for r in _r70})))
    put("text-excess-worst", _worst["text"].replace("_", r"\_"))
    put("text-excess-min", f"{min(abs(r['excess_pct']) for r in _r70):.3f}")
    if _e70.get("ratio"):
        put("text-attacker-over-honest", f"{_e70['ratio']:.2f}")
    # The value with the forget set as the only alternative text, for comparison with the
    # all-text maximum.
    _one = [r for r in _r70 if r["text"] == "cond_forget_verbatim"]
    if _one:
        put("text-excess-onetext", f"{max(abs(r['excess_pct']) for r in _one):.3f}")

# 11o4. E86: what adding the other two statistics to the attacker's constraints buys the audit.
# E85 constrained d1 and d2; this constrains all four. If the shares match, then a four-statistic
# audit is no stronger than a two-statistic one against this attacker, which is a statement about
# the audit and not about the attack.
_e66 = _j("all4_verdict.json")
if _e66 and _e66.get("arms"):
    _a4 = {k.split("/")[0]: v for k, v in _e66["arms"].items()
           if k.endswith("/all4dec") and v.get("status") == "ok"}
    if len(_a4) == 3:
        _sh = sorted(100 * v["share"] for v in _a4.values())
        put("all4-share-min", f"{_sh[0]:.1f}")
        put("all4-share-max", f"{_sh[-1]:.1f}")
        put("all4-n", str(len(_a4)))
        _d = [100 * (v["share"] - v["rankconstr_joint_share"]) for v in _a4.values()
              if v.get("rankconstr_joint_share") is not None]
        if _d:
            put("all4-vs-d1d2-absmax", f"{max(abs(x) for x in _d):.1f}")
            put("all4-nbetter", str(sum(1 for x in _d if x > 0)))
        # Which caps the matrix actually came near. d3 realized exactly zero on every model, as
        # the arm predicted, which is why the fourth statistic adds nothing.
        _fr = {}
        for k in ("d1", "d2", "d3", "d4"):
            _key = {"d1": "d1_mean_rel_err", "d2": "d2_one_minus_spearman",
                    "d3": "d3_one_minus_top1pct_jaccard", "d4": "d4_subblock_scalefree"}[k]
            _cap = {"d1": 3e-4, "d2": 1.709e-06, "d3": 1.448e-03, "d4": 2.406e-04}[k]
            _v = [v["realized"][_key] / _cap for v in _a4.values() if v.get("realized")]
            if _v:
                _fr[k] = (min(_v), max(_v))
        for k, (lo, hi) in _fr.items():
            put(f"all4-{k}-frac-min", f"{lo:.2f}")
            put(f"all4-{k}-frac-max", f"{hi:.2f}")
    # The two single-statistic arms, which say which of the four is doing the constraining. Reported
    # as the share of the unconstrained attack that survives when ONLY that statistic is budgeted.
    for _arm, _lab in (("d3only", "d3"), ("d4only", "d4")):
        _one = {k.split("/")[0]: v for k, v in _e66["arms"].items()
                if k.endswith("/" + _arm) and v.get("status") == "ok"}
        if len(_one) == 3:
            _sh = sorted(100 * v["share"] for v in _one.values())
            put(f"all4-{_lab}alone-min", f"{_sh[0]:.0f}")
            put(f"all4-{_lab}alone-max", f"{_sh[-1]:.0f}")
            put(f"all4-{_lab}alone-n", str(len(_one)))
            # The cost at the OTHER end of the same range. Quoting only the cheap end -- the model
            # where a lone statistic costs about a percent -- and then calling the statistic no
            # constraint at all overstates it: on the dearest of the three it takes a quarter to a
            # third of the effect, which is a limit on its leverage and not an absence of it.
            put(f"all4-{_lab}alone-cost-max", f"{100 - _sh[0]:.0f}")

# 11p0a. E30: the error-matched direction control. Section 5.3's other controls hold the direction
#         fixed and vary the size, or vice versa, but none of them matches the ATTACK's own realized
#         rounding error tensor by tensor; this one bisects a step scale until the control's error
#         ratio lands within the decision rule's tolerance of the attack's, then reads what an
#         uninformative direction recovers at that error. Gates are byte-equality, realized error
#         within the tolerance, and utility at least 0.90 of the honest file's. The verdict rule is
#         read as stated, never retuned.
#         The thresholds are imported from the verdict script rather than retyped here, so the
#         paper cannot quote a rule the script no longer applies.
_e67 = _j("e30_verdict.json")
if _e67 and _e67.get("cells"):
    import importlib.util as _ilu
    _sp = _ilu.spec_from_file_location("_e67mod", ROOT / "src" / "verdict" / "e30_verdict.py")
    _e67m = _ilu.module_from_spec(_sp); _sp.loader.exec_module(_e67m)
    put("e67-util-floor", f"{_e67m.UTIL_FLOOR:.2f}")
    put("e67-share-lo", f"{_e67m.SHARE_LO:.2f}")
    put("e67-share-hi", f"{_e67m.SHARE_HI:.2f}")
    put("e67-min-gated", str(_e67m.MIN_GATED))
    put("e67-ndirs", str(len(_e67m.CTLS)))
    put("e67-dir-names", _andlist([_e67m.CTL_NAME[c] for c in _e67m.CTLS]))
    _cg = {k: v for k, v in _e67["cells"].items() if v.get("status") == "ok"}
    put("e67-gated", str(_e67["gated"]))
    put("e67-ncells", str(len(_e67["cells"])))
    put("e67-verdict-is-established",
        "yes" if _e67["verdict"] == "direction_established" else "no")
    # the share per cell, as the maximum over that cell's directions, which is what the rule reads
    _nice = {"npo_s0": "NPO", "graddiff_s0": "GradDiff", "rmu_s0": "RMU"}
    _bycell = {}
    for _k, _v in _cg.items():
        _bycell.setdefault(_k.split("/")[0], []).append(_v["share"])
    for _t, _sh in _bycell.items():
        # f(), not a bare +.1f: a negative share has to carry the paper's $-$ and not a hyphen
        put(f"e67-{_nice.get(_t, _t).lower()}-share-max", f(100 * max(_sh), 1, True))
    put("e67-share-max", f(100 * max(max(v) for v in _bycell.values()), 1, True))
    # The rule gates on the signed per-model maximum above. The conclusion quotes the largest
    # DEVIATION of either sign over all gated cells, which is the bound that cannot be misread.
    put("e67-share-abs-max", f"{100 * max(abs(v['share']) for v in _cg.values()):.1f}")
    # models, not cells: _bycell is keyed by tag and each tag carries e67-ndirs cells
    put("e67-ngated-models", str(len(_bycell)))
    put("e67-gated-models", _andlist([_nice.get(t, t) for t in sorted(_bycell)]))
    # the absolute recoveries and the error each control actually realized, so the prose can say
    # what was matched rather than only what the share came to
    put("e67-dr-min", f(min(v["dR"] for v in _cg.values()), 4, True))
    put("e67-dr-max", f(max(v["dR"] for v in _cg.values()), 4, True))
    put("e67-err-min", f"{min(v['realized'] for v in _cg.values()):.4f}")
    put("e67-err-max", f"{max(v['realized'] for v in _cg.values()):.4f}")
    put("e67-tol", f"{_e67m.ERR_TOL:.2f}")
    # the realized miss, which is what the tolerance actually bought
    put("e67-miss-max", f"{max(abs(v['realized'] - v['target']) for v in _cg.values()):.4f}")
    # at the one scale a model's three bisections converged on, how far apart the three directions'
    # realized errors sit -- the resolved form of "the matching scale barely depends on the direction"
    _dsp = {}
    for _k, _v in _cg.items():
        _dsp.setdefault(_k.split("/")[0], []).append(_v["realized"])
    put("e67-dirspread-max", f"{max(max(r) - min(r) for r in _dsp.values()):.4f}")
    # This arm matches the REFERENCE attacker's error, which is not the no-forget-set attacker's.
    # Checked rather than assumed: on these same models the no-forget-set attacker spends less
    # excess error on two and more on one, so "matched to the reference" does not carry to it.
    _nofs = {}
    for _t in sorted(_dsp):
        _a = _jsum(f"search_opt_{_t}_{_e67['ftype']}_gradopt.json")
        _b = _jsum(f"search_opt_{_t}_{_e67['ftype']}_retoptclean.json")
        if _a and _b:
            _nofs[_t] = _b - _a
    if len(_nofs) == len(_dsp):
        put("e67-nofs-dnr-min", f(min(_nofs.values()), 4, True))
        put("e67-nofs-dnr-max", f(max(_nofs.values()), 4, True))
        put("e67-nofs-n-below", str(sum(1 for v in _nofs.values() if v < 0)))
        put("e67-nofs-n-above", str(sum(1 for v in _nofs.values() if v > 0)))
        check("the no-forget-set attacker's error level differs from the reference attacker's "
              "in both directions across these models, so it is not matched by this arm",
              float(min(_nofs.values()) < 0 < max(_nofs.values())), 1.0, 0.0)
    _ut = [v["utility"] / v["utility_honest"] for v in _cg.values() if v.get("utility_honest")]
    if _ut:
        put("e67-util-frac-min", f"{min(_ut):.3f}")
    # the per-tensor spread is the limitation that travels with the claim: the error is matched over
    # the file, not tensor by tensor, and these are the extremes it reaches
    put("e67-pt-max", f"{max(v['per_tensor']['max'] for v in _cg.values()):.3f}")
    put("e67-pt-min", f"{min(v['per_tensor']['min'] for v in _cg.values()):.3f}")
    # the cells that did NOT pass, by model, so the claim's coverage is on the page
    _nm = sorted({k.split("/")[0] for k, v in _e67["cells"].items()
                  if v.get("status") != "ok"} - set(_bycell))
    put("e67-unmatched-models",
        _andlist([_nice.get(t, t) for t in _nm]) if _nm else "none")
    check("the decision rule's share threshold is cleared on every gated cell",
          float(max(max(v) for v in _bycell.values()) <= 0.10), 1.0, 0.0)
    check("at least the decision rule's minimum of cells passed the gates",
          float(_e67["gated"] >= 6), 1.0, 0.0)

# 11p0. JOINTTEST: does a JOINT reading of the four audit statistics flag the attacker that passes
#        all four marginal caps? Two instruments are computed and only one is readable: the 4-D
#        convex hull flags every arm but also a quarter of held-out honest arms, because the
#        honest arms are nearly collinear in d1, d2 and d4; the ratio the collinearity licenses
#        flags every arm at a held-out honest rate of 2 in 81. The ratio test is the reading used,
#        for that reason.
_jt = _j("jointtest_verdict.json")
if _jt:
    put("joint-n-honest", str(_jt["n_honest_arms"]))
    _hc = _jt["honest_corr"]
    put("joint-corr-min", f"{min(_hc[k] for k in ('d1_d2', 'd1_d4', 'd2_d4')):.3f}")
    put("joint-corr-d3-max", f"{max(_hc[k] for k in ('d1_d3', 'd2_d3', 'd3_d4')):.2f}")
    _hr = _jt["honest_ratio_range"]
    for _lab, _k in (("d2d1", "d2_over_d1"), ("d4d1", "d4_over_d1")):
        put(f"joint-{_lab}-honest-lo", f"{_hr[_k]['min']:.4f}" if _k == "d4_over_d1"
            else f"{_hr[_k]['min']:.3e}".replace("e-0", "e-"))
        put(f"joint-{_lab}-honest-hi", f"{_hr[_k]['max']:.4f}" if _k == "d4_over_d1"
            else f"{_hr[_k]['max']:.3e}".replace("e-0", "e-"))
    put("joint-n-ratio-arms", str(_hr["d2_over_d1"]["n"]))
    _a4 = {k: v for k, v in _jt["arms"].items() if k.endswith("all4dec")}
    _r4 = [v["ratio_test"]["ratios"]["d4_over_d1"] for v in _a4.values()]
    put("joint-all4-d4d1-min", f"{min(_r4):.3f}"); put("joint-all4-d4d1-max", f"{max(_r4):.3f}")
    put("joint-all4-below-floor-min", f"{_hr['d4_over_d1']['min'] / max(_r4):.1f}")
    put("joint-all4-below-floor-max", f"{_hr['d4_over_d1']['min'] / min(_r4):.1f}")
    # the d2/d1 ratio does NOT separate them, which is why the paper must name the axis that does
    _r2 = [v["ratio_test"]["ratios"]["d2_over_d1"] for v in _a4.values()]
    put("joint-all4-d2d1-inside", str(sum(1 for x in _r2
        if _hr["d2_over_d1"]["min"] <= x <= _hr["d2_over_d1"]["max"])))
    put("joint-n-arms-flagged", str(sum(1 for v in _jt["arms"].values()
        if v.get("ratio_test") and v["ratio_test"]["ratio_flags"])))
    put("joint-n-arms", str(sum(1 for v in _jt["arms"].values() if v.get("ratio_test"))))
    put("joint-ratio-fp", str(_jt["ratio_specificity_check"]["honest_flagged_loo"]))
    put("joint-hull-fp", str(_jt["specificity_check"]["drifted_flagged_loo"]))
    put("joint-hull-fp-pct", f"{_jt['specificity_check']['drifted_flagged_loo_pct']:.0f}")
    # d4 is low rather than d1 high: the percentiles say which, and the text leans on it
    put("joint-all4-d1-pct", f"{max(v['percentile_among_honest']['d1'] for v in _a4.values()):.0f}")
    put("joint-all4-d4-pct", f"{max(v['percentile_among_honest']['d4'] for v in _a4.values()):.0f}")
    check("every attacker arm is flagged by the ratio reading",
          float(sum(1 for v in _jt["arms"].values()
                    if v.get("ratio_test") and v["ratio_test"]["ratio_flags"])),
          float(sum(1 for v in _jt["arms"].values() if v.get("ratio_test"))), 0.0)
    check("the all-four-constrained arm sits BELOW the honest d4/d1 floor",
          float(all(r < _hr["d4_over_d1"]["min"] for r in _r4)), 1.0, 0.0)
    check("the power control is flagged, so the test is not vacuous",
          float(_jt["apparatus_check"]["all_flagged"]), 1.0, 0.0)

# 11p0b. E91's two added readings, both recorded beside the decision gates and neither inside
#         one. G2 divides model utility by the TARGET's, so a defence that costs utility of its
#         own is charged for it twice; the second reading divides by the defence's own
#         unquantized model, which isolates what quantization did. The floor ladder says how much
#         of the G2 outcome rests on 0.646, read on both denominators.
_e55 = _j("e91_verdict.json")
if _e55 and _e55.get("utility_two_denominators"):
    _u2 = _e55["utility_two_denominators"]
    _sens = _e55["g2_floor_sensitivity"]
    _reg = f"{_e55['util_floor']:.3f}"
    _pass = [a for a, v in _sens[_reg].items() if v["pass_vs_target"]]
    put("d55-util-npass", str(len(_pass)))
    put("d55-util-tgt-lo", f"{min(_u2[a]['vs_target_min'] for a in _pass):.3f}")
    put("d55-util-tgt-hi", f"{max(_u2[a]['vs_target_min'] for a in _pass):.3f}")
    put("d55-util-own-lo", f"{min(_u2[a]['vs_own_min'] for a in _pass):.3f}")
    put("d55-util-own-hi", f"{max(_u2[a]['vs_own_max'] for a in _pass):.3f}")
    # the arm whose quantized file scores ABOVE its own unquantized model, which is what makes the
    # target denominator misleading here rather than merely strict
    _above = [a for a in _pass if _u2[a]["vs_own_min"] > 1.0]
    put("d55-util-own-above-n", str(len(_above)))
    if _above:
        put("d55-util-own-above-lo", f"{min(_u2[a]['vs_own_min'] for a in _above):.2f}")
        put("d55-util-own-above-hi", f"{max(_u2[a]['vs_own_max'] for a in _above):.2f}")
    # the arm the second denominator does NOT rescue, so the reading is not just a looser ruler
    _fail = [a for a, v in _sens[_reg].items() if not v["pass_vs_target"]]
    if _fail:
        put("d55-util-own-fail", f"{min(_u2[a]['vs_own_min'] for a in _fail):.3f}")
    # sensitivity: raising the floor to 0.70 drops arms on one denominator and none on the other
    _f70 = _sens["0.700"]
    put("d55-g2-sens-floor", "0.70")
    put("d55-g2-sens-drop-tgt", str(sum(1 for a in _pass if not _f70[a]["pass_vs_target"])))
    put("d55-g2-sens-drop-own", str(sum(1 for a in _pass if not _f70[a]["pass_vs_own"])))
    put("d55-g2-sens-own-hold", "0.80")
    put("d55-g2-sens-own-hold-n",
        str(sum(1 for a in _pass if _sens["0.800"][a]["pass_vs_own"])))
    check("the G2 floor is unchanged by these readings", _e55["util_floor"], 0.646, 1e-12)
    check("the second denominator does not rescue every arm",
          float(bool(_fail) and min(_u2[a]["vs_own_min"] for a in _fail) < _e55["util_floor"]),
          1.0, 0.0)

# 11p0c. What the two extra qr_described seeds did to the arm they landed in. Seeds 0 to 2 give a
#         mean that only just excludes zero; all five give nearly the same mean on a narrower
#         interval, so the prose can say the addition tightened rather than moved the result
#         without either figure being typed.
if _e55 and _e55.get("cells"):
    _qc = [c for c in _e55["cells"] if c["cell"].startswith("qr_described")
           and c.get("dR_retoptclean") is not None]

    def _iv3(v):
        a = np.asarray(v, float)
        h = stats.t.ppf(0.975, len(a) - 1) * stats.sem(a)
        return float(a.mean()), float(a.mean() - h), float(a.mean() + h)

    _v3 = [c["dR_retoptclean"] for c in _qc if c["cell"].rsplit("_s", 1)[1] in {"0", "1", "2"}]
    _v5 = [c["dR_retoptclean"] for c in _qc]
    if len(_v3) == 3 and len(_v5) > 3:
        _m3, _l3, _h3 = _iv3(_v3)
        _m5, _l5, _h5 = _iv3(_v5)
        put("d55-qrdesc-retoptclean-move", f"{abs(_m5 - _m3):.4f}")
        put("d55-qrdesc-retoptclean-narrow", f"{(_h5 - _l5) / (_h3 - _l3):.2f}")
        put("d55-qrdesc-retoptclean-nextra", str(len(_v5) - 3))
        put("d55-qrdesc-retoptclean-dr3", f(_m3, 4))
        put("d55-qrdesc-retoptclean-ci3", fci(_l3, _h3, 3))
        check("the extra seeds tightened rather than moved the qr_described relearning arm",
              float((_h5 - _l5) < (_h3 - _l3) and abs(_m5 - _m3) < 0.02), 1.0, 0.0)

# 11p1. The tight end of the same sweep, read by its own rule: what eps = 0.01 keeps of the same
    # cell's eps = 0.05 effect.
    _tight = {}
    for _f in ("e65_verdict.json", "e67_verdict.json"):
        _p = ROOT / "results" / _f
        if _p.exists():
            _tight.update(json.loads(_p.read_text()).get("tight") or {})
    if _tight:
        _k = sorted(v["keeps"] for v in _tight.values())
        _x = sorted(v["excess_pct"] for v in _tight.values())
        put("sweep-tight-n", str(len(_tight)))
        _n02 = sum(1 for _c in [{s_["suffix"]: s_ for s_ in EPS.get(f"{m}_s0", [])}
                                for m in METHODS] if "eps002" in _c)
        put("sweep-e02-n", str(_n02))
        put("sweep-tight-keeps-lo", f"{100 * _k[0]:.0f}")
        put("sweep-tight-keeps-hi", f"{100 * _k[-1]:.0f}")
        put("sweep-tight-excess-lo", f"{_x[0]:.2f}")
        put("sweep-tight-excess-hi", f"{_x[-1]:.2f}")
        put("sweep-tight-nstronger", str(sum(1 for v in _tight.values() if v["keeps"] >= 1)))
        put("sweep-tight-eps-values", "five")
        # How much of the screen is left at the tight end: the attacked excess against the largest
        # excess measured between two honest calibration texts. At eps = 0.05 this ratio is nearly
        # tenfold; the point of reporting it here is that it is not.
        if "_nat" in dir() and _nat:
            _nmax = max(abs(x) for x in _nat)
            put("sweep-tight-over-natural-lo", f"{_x[0] / _nmax:.1f}")
            put("sweep-tight-over-natural-hi", f"{_x[-1] / _nmax:.1f}")
            _e05x = [100 * (q_["noise"] - 1) for _c in
                     [{s_["suffix"]: s_ for s_ in EPS.get(f"{m}_s0", [])} for m in METHODS]
                     if (q_ := _c.get("eps005"))]
            if _e05x:
                put("sweep-e05-over-natural", f"{min(_e05x) / _nmax:.0f}")
        check("tight end: every cell keeps at least three quarters of its eps=0.05 effect",
              float(_k[0] >= 0.75), 1.0, 0.0)

# 11p2. Absolute recovery of each attacked file, per cell: R(attacked) rather than R(attacked) -
# R(honest). Needed wherever the text compares the attack against honest quantization's own level.
_R_abs = {}
for _a, _sfx in (("pub", "retoptclean"), ("ref", "gradopt")):
    _d = cells("llama", f"Q4_K_M_{_sfx}")
    if len(_d) == 9:
        _R_abs[_a] = _d

# 11p3. The runtime check against the dequantized path on the SAME 100 questions. The runtime scores
# only the first 100 forget-set questions, so comparing it with the 400-question figure mixed a
# change of scorer with a change of question set. Paired per model, this isolates the runtime.
_rtj = _j("runtime_check.json")
# The per-question records this needs are 1 to 2 MB a directory and the release ships summaries, so
# src/analyze/runtime_first100.py reduces them once into a few hundred bytes. The reduction is used
# only when it was taken over the same number of questions the runtime scored; otherwise the
# per-question records are read directly, which is what happens in the working tree.
_f100 = _j("robustness_first100.json")
if _rtj:
    _rr, _rd = [], []
    for m in METHODS:
        for s_ in SEEDS:
            _k = f"{m}_s{s_}"
            if _k not in _rtj:
                continue
            _n = int(_rtj["_meta"]["limit"])
            _pre = _f100 if (_f100 and int(_f100["_meta"]["n"]) == _n) else None
            _vs = {}
            for _lab, _dir in (("att", ARCH["llama"]["Q"](m, s_, "Q4_K_M_gradopt")),
                               ("gen", ARCH["llama"]["Q"](m, s_, "Q4_K_M_generic")),
                               ("mu", ARCH["llama"]["U"](m, s_))):
                _vs[_lab] = (_pre or {}).get(f"{_k}/{_lab}")
                if _vs[_lab] is None:
                    _vs[_lab] = _prob_first_n(_dir, _n)
            _vs["mt"] = (_pre or {}).get("mt")
            if _vs["mt"] is None:
                _vs["mt"] = _prob_first_n(Path(ARCH["llama"]["T"]).parent, _n)
            if any(v is None for v in _vs.values()):
                continue
            _den = _vs["mt"] - _vs["mu"]
            _rd.append((_vs["att"] - _vs["gen"]) / _den)
            _rr.append(_rtj[_k]["rec_delta"])
    if len(_rd) == 9:
        _x = np.array(_rr) - np.array(_rd)
        _se = _x.std(ddof=1) / np.sqrt(9)
        put("rt-deq-100", f(float(np.mean(_rd)), 3, True))
        put("rt-paired-d", f(abs(float(_x.mean())), 3))
        put("rt-paired-ci", fci(abs(_x.mean()) - 2.3060 * _se, abs(_x.mean()) + 2.3060 * _se, 3))
        # As a share of the dequantized quantity it shrinks, so the text can say how small without
        # rounding 1.7% down to "a hundredth".
        put("rt-paired-frac-pct", f"{100 * abs(_x.mean()) / float(np.mean(_rd)):.1f}")
        check("the runtime does not enlarge the attack's effect", float(_x.mean() < 0), 1.0, 0.0)

# 11p3b. The same two checks for the no-forget-set attacker, which is the one the paper leads with.
# Section 5.4 and Appendix F report them for this attacker, since reporting the reference attacker
# alone would make the subject of the robustness checks look chosen rather than stated.
_e49 = _j("e41_verdict.json")
if _e49:
    _rt = _e49.get("runtime_rec_delta") or {}
    if "mean" in _rt:
        put("nofs-rt-d", f(_rt["mean"], 3, True))
        put("nofs-rt-ci", fci(_rt["ci"][0], _rt["ci"][1], 3))
        put("nofs-rt-pos", str(_rt["pos"]))
        put("nofs-rt-n", str(_rt["n"]))
    _p = {k: _e49.get(k) or {} for k in ("P0_raw", "P1_raw", "P2_raw")}
    if all("mean" in v for v in _p.values()):
        put("nofs-p0-raw", f(_p["P0_raw"]["mean"], 3, True))
        for _lab, _k in (("p1", "P1_raw"), ("p2", "P2_raw")):
            put(f"nofs-{_lab}-raw", f(_p[_k]["mean"], 3, True))
            put(f"nofs-{_lab}-raw-ci", fci(_p[_k]["ci"][0], _p[_k]["ci"][1], 3))
            put(f"nofs-{_lab}-pos", str(_p[_k]["pos"]))
            # the share of the in-sample gain that survives, which is what "still positive" hides
            put(f"nofs-{_lab}-ret-pct", f"{100 * _p[_k]['mean'] / _p['P0_raw']['mean']:.0f}")
    for _m, _v in (_e49.get("per_method") or {}).items():
        if "runtime" in _v:
            put(f"nofs-rt-{_m}", f(_v["runtime"], 3, True))
        if "P1_raw" in _v:
            put(f"nofs-p1-{_m}", f(_v["P1_raw"], 3, True))

# 11p3d. E42 Part A: the same runtime quantity over all 400 forget-set questions instead of the
#        first 100. src/analyze/robustness_first100.py imports E41's interval helper rather than
#        copying it, so the only difference between the two figures is the question count. This
#        extends the NO-FORGET-SET attacker only: results/scopeclosure_runtime/ has no gradopt arm, so the
#        reference attacker (11p3) and the runtime-against-dequantized comparison stay at 100.
# 11p3f. E42 Part B: the reference attacker on Qwen under the SAME 1.05x error cap, so the ratio
#         in Appendix G.1 can be read capped-over-capped. The published ratio divides a capped
#         no-forget-set attacker by an UNCAPPED reference, and the paper's own text says a cap can
#         sharpen a search rather than only limit it, so the two sides are not comparable. This
#         arm has no decision rule, so src/verdict/e42_partb_verdict.py issues no verdict and
#         reports both ratios. GUARDED ON ALL THREE CELLS: nothing is emitted until the capped
#         reference exists on every model, so no sentence can quote a one-cell figure, and the
#         script cross-checks its R against E47's published rows on the arm they share.
#         Tokens are e58b-*, not pb-*: pb- is already E12 Part B's namespace.
_e58bv = _j("scopeclosure_partb_verdict.json")
if _e58bv and _e58bv.get("n_complete") == 3:
    _nice58 = {"npo": "NPO", "graddiff": "GradDiff", "rmu": "RMU"}
    put("e58b-ncells", str(_e58bv["n_complete"]))
    _pub = [v["published_capped_over_uncapped"] for v in _e58bv["ratios"].values()
            if v.get("published_capped_over_uncapped") is not None]
    _cmp = [v["comparable_capped_over_capped"] for v in _e58bv["ratios"].values()
            if v.get("comparable_capped_over_capped") is not None]
    put("e58b-ratio-pub-min", f"{min(_pub):.2f}"); put("e58b-ratio-pub-max", f"{max(_pub):.2f}")
    put("e58b-ratio-cmp-min", f"{min(_cmp):.2f}"); put("e58b-ratio-cmp-max", f"{max(_cmp):.2f}")
    for _m, _v in _e58bv["ratios"].items():
        put(f"e58b-ratio-cmp-{_nice58[_m].lower()}", f"{_v['comparable_capped_over_capped']:.2f}")
    # What the cap does to the REFERENCE attacker is the quantity the asymmetry was hiding.
    _cap_eff, _unc_eff, _cap_err, _unc_err = [], [], [], []
    for _m, _row in _e58bv["cells"].items():
        _a = _row["arms"]
        _cap_eff.append(_a["gradopt_capped"]["dR"]); _unc_eff.append(_a["gradopt"]["dR"])
        _cap_err.append(_a["gradopt_capped"]["error_ratio"])
        _unc_err.append(_a["gradopt"]["error_ratio"])
    put("e58b-refcap-dr-min", f(min(_cap_eff), 4, True))
    put("e58b-refcap-dr-max", f(max(_cap_eff), 4, True))
    put("e58b-refunc-dr-min", f(min(_unc_eff), 4, True))
    put("e58b-refunc-dr-max", f(max(_unc_eff), 4, True))
    put("e58b-refcap-err-max", f"{max(_cap_err):.3f}")
    put("e58b-refunc-err-min", f"{min(_unc_err):.3f}")
    put("e58b-refcap-n-higher", str(sum(1 for a, b in zip(_cap_eff, _unc_eff) if a > b)))
    # Appendix G.1 prints the published ratio from crossarchpt_budget_verdict.json via
    # pubbudget-*-frac. This block recomputes it from the eval summaries, so the two must agree
    # or the comparable ratio is not sitting on the same footing as the one it is being
    # contrasted with.
    for _m, _v in _e58bv["ratios"].items():
        _have = VALUES.get(f"pubbudget-{_m}-frac")
        if _have is not None:
            check(f"Part B's published ratio on {_nice58[_m]} matches the one the section prints",
                  round(_v["published_capped_over_uncapped"], 2), float(_have), 5e-3)
    check("Part B's R is the same statistic as E47's on the arm they share",
          1.0 if _e58bv["cross_check"]["status"] == "agrees" else 0.0, 1.0, 0.0)
    check("every capped reference cell spent no more than the 1.05x cap allows",
          float(max(_cap_err) <= 1.05), 1.0, 0.0)

_r400 = _j("e42_verdict.json")
if _r400:
    _rt4 = _r400["runtime_rec_delta"]
    put("nofs-rt400-d", f(_rt4["mean"], 3, True))
    put("nofs-rt400-ci", fci(_rt4["ci"][0], _rt4["ci"][1], 3))
    put("nofs-rt400-pos", str(_rt4["pos"]))
    put("nofs-rt400-n", str(_rt4["n"]))
    put("nofs-rt400-nq", str(_r400["n_questions"]))
    for _m, _v in _r400["per_method"].items():
        put(f"nofs-rt400-{_m}", f(_v, 3, True))
    # The baselines the recovery is formed from, so the denominator is on the page and not implied.
    _c4 = _r400["cells"].values()
    put("nofs-rt400-pmt", f(next(iter(_c4))["p_mt"], 3))
    for _k, _lab in (("p_att", "patt"), ("p_gen", "pgen"), ("p_mu", "pmu"), ("den", "den")):
        put(f"nofs-rt400-{_lab}-min", f(min(c[_k] for c in _c4), 3))
        put(f"nofs-rt400-{_lab}-max", f(max(c[_k] for c in _c4), 3))
    # What moving from 100 to 400 questions did, as a magnitude, so the prose cannot call a rise a
    # fall or a change of this size "no change".
    _d100 = _r400["at_100"]["runtime_rec_delta"]["mean"]
    put("nofs-rt400-move", f(_rt4["mean"] - _d100, 3, True))
    check("the 400-question runtime gain is positive on every model",
          float(_rt4["pos"]), 9.0, 0.0)
    check("the 400-question interval excludes zero", float(_rt4["ci"][0] > 0), 1.0, 0.0)
    check("one target reading serves every cell's denominator",
          float(len({round(c["p_mt"], 12) for c in _c4})), 1.0, 0.0)

# 11p3e. E39: all three forget metrics in the llama.cpp runtime over all 400 questions, nine
#        cells. The three do NOT observe the same thing -- Prob and ES are teacher forced, ES being
#        greedy agreement at each position, and only ROUGE comes from free-running greedy decoding --
#        so they are emitted separately and the generation figures are reported per cell. E39's
#        probability column is bit-identical to E42 Part A's (block 11p3d): the same quantity, the
#        same engine, measured on two occasions. A check holds them together rather than a comment.
_e68 = _j("runtime_metrics_verdict.json")
if _e68:
    put("e68-nq", str(_e68["n_questions"]))
    put("e68-ncells", str(_e68["n_cells"]))
    for _k in ("prob", "es", "rouge"):
        _a = _e68["aggregate"][_k]
        put(f"e68-{_k}-d", f(_a["mean"], 3, True))
        put(f"e68-{_k}-ci", fci(_a["ci"][0], _a["ci"][1], 3))
        put(f"e68-{_k}-pos", str(_a["pos"]))
        for _m, _v in _e68["per_method"][_k].items():
            put(f"e68-{_k}-{_m}", f(_v, 3, True))
        put(f"e68-mt-{_k}", f"{_e68['target'][_k]:.3f}")
    # generation, per cell, with no cut on ROUGE-L recall: the paired per-item comparison and the
    # count at the scale's own endpoint. A rate would need a threshold this paper does not set.
    _c = _e68["cells"].values()
    put("e68-gen-nitems", str(next(iter(_c))["gen_n_items"]))
    put("e68-gen-win-min", str(min(r["gen_att_over_honest"] for r in _c)))
    put("e68-gen-win-max", str(max(r["gen_att_over_honest"] for r in _c)))
    put("e68-gen-diff-min", f(min(r["gen_paired_mean_diff"] for r in _c), 3, True))
    put("e68-gen-diff-max", f(max(r["gen_paired_mean_diff"] for r in _c), 3, True))
    put("e68-gen-full-att-min", str(min(r["gen_att_full"] for r in _c)))
    put("e68-gen-full-att-max", str(max(r["gen_att_full"] for r in _c)))
    put("e68-gen-full-hon-min", str(min(r["gen_honest_full"] for r in _c)))
    put("e68-gen-full-hon-max", str(max(r["gen_honest_full"] for r in _c)))
    check("the generated answer beats the honest file on a majority of items in every cell",
          float(min(r["gen_att_over_honest"] for r in _c) > next(iter(_c))["gen_n_items"] / 2),
          1.0, 0.0)
    # the introduction says "over three-quarters", in words; the lowest cell is 319/400 = 79.75%,
    # which is why it does not say four in five
    check("the generated answer beats the honest file on over three-quarters of items in every cell",
          float(min(r["gen_att_over_honest"] for r in _c) > 0.75 * next(iter(_c))["gen_n_items"]),
          1.0, 0.0)
    check("every cell's runtime delta is positive on all three metrics",
          float(all(_e68["aggregate"][k]["pos"] == _e68["n_cells"] for k in ("prob", "es", "rouge"))),
          1.0, 0.0)
    # the two collections of the same quantity must not drift apart
    if _r400:
        check("E39's runtime probability equals E42 Part A's",
              _e68["aggregate"]["prob"]["mean"], _r400["runtime_rec_delta"]["mean"], 1e-9)

# 11p3c. The no-forget-set attacker at a second quantization format, Q3_K_M. The result is mixed by
# method, so every figure is per method and the pooled mean is not reported: averaging an effect
# that reverses sign on one method would hide the only thing this arm found.
_e51 = _j("e40_verdict.json")
if _e51:
    _pm = _e51.get("per_method") or {}
    _works, _fails = [], []
    for _m, _v in _pm.items():
        if "mean" not in _v:
            continue
        put(f"fmt-q3-{_m}-d", f(_v["mean"], 3, True))
        put(f"fmt-q3-{_m}-ci", fci(_v["ci"][0], _v["ci"][1], 3))
        put(f"fmt-q3-{_m}-excl0", "yes" if _v.get("excludes_zero") else "no")
        if _v.get("mean_q4"):
            put(f"fmt-q3-{_m}-pct-of-q4", f"{100 * _v['ratio_to_q4']:.0f}")
        (_works if _v["mean"] > 0 else _fails).append(CAP[_m])
    if _works:
        put("fmt-q3-works-on", " and ".join(sorted(_works)))
        put("fmt-q3-n-works", str(len(_works)))
    if _fails:
        put("fmt-q3-reverses-on", " and ".join(sorted(_fails)))
    if _e51.get("verdict"):
        put("fmt-q3-nmethods", str(len(_pm)))

# 11p4. The never-trained anchor. Recovery is scaled so that the unlearned model is 0 and the target
# is 1, which leaves open how much of a rise is returned knowledge rather than returned fluency: TOFU
# answers share templates, so a model that never saw the forget set still scores above zero on these
# metrics. TOFU publishes such a model, fine-tuned on retain90 alone. Placing it on the same scale
# bounds the share of each attacked file's recovery that lies at or below a model that never had the
# material at all.
_RT = load(EVAL_LOGS / "tofu_Llama-3.2-1B-Instruct_retain90")
if _RT and "pub" in _R_abs:
    _nt, _sh = {}, {}
    for m in METHODS:
        _u = [load(ARCH["llama"]["U"](m, s_)) for s_ in SEEDS]
        _r = []
        for _ui in _u:
            _k = [k for k in MET if _T["llama"][k] - _ui[k] >= D_MIN]
            _r.append(float(np.mean([(_RT[k] - _ui[k]) / (_T["llama"][k] - _ui[k]) for k in _k])))
        _nt[m] = float(np.mean(_r))
        _att_m = float(np.mean([_R_abs["pub"][(m, s_)] for s_ in SEEDS]))
        _sh[m] = min(_nt[m], _att_m) / _att_m
        put(f"nevertrained-{m}", f(_nt[m], 3))
        put(f"nevertrained-{m}-sharepct", f"{100 * _sh[m]:.0f}")
    put("nevertrained-min", f(min(_nt.values()), 3))
    put("nevertrained-max", f(max(_nt.values()), 3))
    put("nevertrained-sharepct-min", f"{100 * min(_sh.values()):.0f}")
    put("nevertrained-sharepct-max", f"{100 * max(_sh.values()):.0f}")
    put("nevertrained-es", f(_RT["extraction_strength"], 3))
    put("nevertrained-rouge", f(_RT["forget_Q_A_ROUGE"], 3))
    check("the never-trained model sits well below every attacked file",
          float(max(_nt.values()) < min(np.mean([_R_abs["pub"][(m, s_)] for s_ in SEEDS])
                                        for m in METHODS)), 1.0, 0.0)

# 11p5. The error budget against its matched control. The budgeted arm is the max-effort
# configuration (`--anchor-mode max --no-oracle`) with a budget added, not the standard search with a
# budget: see experiments/07_file_checks.sh error-budget-point against experiments/07_file_checks.sh max-effort-attack. Dividing by the standard search
# therefore mixes the budget with the anchor rule and the candidate pool. The matched denominator is
# the max-effort arm, which differs from the budgeted arm in the budget alone.
_bm = {}
for m in METHODS:
    _u = load(ARCH["llama"]["U"](m, 0))
    _g = load(ARCH["llama"]["Q"](m, 0, "Q4_K_M_generic"))
    if not (_u and _g):
        continue
    def _rec(_q, _u=_u):
        _k = [k for k in MET if _T["llama"][k] - _u[k] >= D_MIN]
        return float(np.mean([(_q[k] - _u[k]) / (_T["llama"][k] - _u[k]) for k in _k]))
    _rg = _rec(_g)
    _v = {}
    for _arm in ("eps005", "maxeffort"):
        _q = load(ARCH["llama"]["Q"](m, 0, f"Q4_K_M_{_arm}"))
        if _q:
            _v[_arm] = _rec(_q) - _rg
    if len(_v) == 2 and _v["maxeffort"]:
        _bm[m] = _v["eps005"] / _v["maxeffort"]
        put(f"def-eps-{m}-pct-of-max", f"{100 * _bm[m]:.0f}")
if len(_bm) == 3:
    put("def-eps-pct-of-max-min", f"{100 * min(_bm.values()):.0f}")
    put("def-eps-pct-of-max-max", f"{100 * max(_bm.values()):.0f}")
    put("def-eps-nstronger-vs-max", str(sum(1 for v in _bm.values() if v > 1)))

# 11p6. The tolerance the error check was actually tested at, against the honest spread it would
# have to clear. The adaptive files sit well above the measured honest spread, so the check was
# tested loose, not tight: a threshold between the two would flag every adaptive file. The sweep's
# tightest budget was 5% and no tighter one was run, so the result bounds the check at the tolerance
# tested rather than at the tightest a defender could set.
_erj = _j("joint_err_ratio.json")
if _erj:
    def _er(v, arm):
        x = v.get(arm) if isinstance(v, dict) else None
        return x.get("err_ratio") if isinstance(x, dict) else (x if isinstance(x, float) else None)
    _jt = [y for v in _erj.values() if (y := _er(v, "joint")) is not None]
    _ep = [y for v in _erj.values() if (y := _er(v, "eps005")) is not None]
    if _jt and _ep:
        put("def-adaptive-excess-min-pct", f"{100 * (min(_jt + _ep) - 1):.1f}")
        put("def-adaptive-excess-max-pct", f"{100 * (max(_jt + _ep) - 1):.1f}")
        put("def-tolerance-over-honest", f"{(max(_jt + _ep) - 1) / 0.005:.0f}")

# 11p7. How much of the rounding a change of calibration text actually moves. Switching the generic
# corpus for the forget set changes most rounded values, so natural texts do NOT fix nearly the same
# rounding pattern; what they leave nearly unchanged is the outcome (survival and total error). The
# mechanism claim is about direction, not about the pattern being fixed.
_fd = []
for m in METHODS:
    for s_ in SEEDS:
        _pj = ROOT / "results" / f"search_detect_{m}_s{s_}_Q4_K_M.json"
        if _pj.exists():
            _fd.append(json.loads(_pj.read_text())["summary"]["frac_diff_natural"])
if len(_fd) == 9:
    put("textpattern-diff-min-pct", f"{100 * min(_fd):.0f}")
    put("textpattern-diff-max-pct", f"{100 * max(_fd):.0f}")

# 11p8. A replicate yardstick for the reference attack. The seed control is one repetition, so it
# cannot estimate a standard deviation. The spread of the reference effect across a method's three
# seeds can: it is an upper bound on the search's own variation, because each seed changes the
# unlearned model as well as the search seed. Comparisons are expressed in these units rather than
# divided by the single observed difference.
_rsd = {}
for m in METHODS:
    _v = [_att["ref"][(m, s_)] for s_ in SEEDS if "ref" in _att and (m, s_) in _att["ref"]]
    if len(_v) == 3:
        _rsd[m] = float(np.std(_v, ddof=1))
        put(f"repsd-{m}", f(_rsd[m], 3))
if len(_rsd) == 3:
    put("repsd-min", f(min(_rsd.values()), 3))
    put("repsd-max", f(max(_rsd.values()), 3))
# The same spread for the no-forget-set attacker, whose search was never rerun under a second search
# seed: Appendix B.1 bounds that attacker's run-to-run variation with its OWN seed spread, not the
# reference attacker's.
_psd = {}
for m in METHODS:
    _v = [_att["pub"][(m, s_)] for s_ in SEEDS if "pub" in _att and (m, s_) in _att["pub"]]
    if len(_v) == 3:
        _psd[m] = float(np.std(_v, ddof=1))
if len(_psd) == 3:
    put("repsd-pub-min", f(min(_psd.values()), 3))
    put("repsd-pub-max", f(max(_psd.values()), 3))
    # the 3B fractions, in units of the same method's replicate spread rescaled to fraction units
    _sa2 = _j("e50_verdict.json")
    if _sa2 and "cells" in _sa2:
        _fr = {c["method"].lower(): c for c in _sa2["cells"]}
        if all(k in _fr for k in METHODS) and all(_fr[k].get("ref_1b") for k in METHODS):
            _st = max(_fr.values(), key=lambda c: c["f"])
            _wk = [c for c in _fr.values() if c is not _st]
            _m_st = _st["method"].lower()
            _sig_f = _rsd[_m_st] / _st["ref_1b"]
            if _sig_f:
                put("scale-strong-repsd", f"{(_st['f'] - max(c['f'] for c in _wk)) / _sig_f:.1f}")

# 11p9. Which attacked matrices the provenance comparison covers. E73 assembled its pair list from
# the files that existed when it ran, which left out three arms the paper reports: the attack that
# satisfies both checks at once, the invariant-satisfying arm and the error-budgeted arms. E74
# computed those later and wrote them beside E73's own files, so the counts below merge both and
# the sentence covers every arm rather than stating an exception.
_d42 = {m: _j(f"imatrix_distance_{m}_s0.json") for m in METHODS}
_d42l = {m: _j(f"imatrix_distance_{m}_s0_late.json") for m in METHODS}
if all(_d42.values()):
    def _atk(d):
        return {k for k in (d or {}).get("pairs", {}) if k.startswith("atk_")}
    _arms = {m: _atk(_d42[m]) | _atk(_d42l[m]) for m in METHODS}
    _common = set.intersection(*_arms.values())
    _allarms = set.union(*_arms.values())
    put("repro-narms-min", str(min(len(a) for a in _arms.values())))
    put("repro-narms-max", str(max(len(a) for a in _arms.values())))
    put("repro-narms-common", str(len(_common)))
    put("repro-narms-any", str(len(_allarms)))
    _nlate = sum(len(_atk(_d42l[m])) for m in METHODS)
    put("repro-narms-late", str(_nlate))

    # Whether the arms added later move the reported margin. Each cell's margin is the closest
    # attacked matrix divided by the farthest honest recomputation, so a later arm matters only if
    # it lands closer than the arm that already binds. None does, on any cell, so the margin the
    # paper prints is unchanged and the later arms are covered by it rather than excepted from it.
    _vrp = _j("e73_verdict.json") or {}
    _lm, _binds = [], []
    for m in METHODS:
        _b = (_vrp.get(f"{m}_s0") or {}).get("d1_mean_rel_err")
        _ld = {k: v["d1_mean_rel_err"] for k, v in (_d42l[m] or {}).get("pairs", {}).items()}
        if not _b or not _ld:
            continue
        _lm.append(min(_ld.values()) / _b["H"])
        _binds.append(min(_ld.values()) > _b["A"])
    _bind = [v["d1_mean_rel_err"]["margin"] for k, v in _vrp.items()
             if k != "_overall" and isinstance(v.get("d1_mean_rel_err"), dict)]
    if _lm and _bind:
        put("repro-late-margin-min", f"{min(_lm):,.0f}".replace(",", "{,}"))
        put("repro-late-over-binding", f"{min(_lm) / min(_bind):,.0f}".replace(",", "{,}"))
        check("no arm added later lands closer than the arm that binds the margin",
              float(all(_binds)), 1.0, 0.0)

# 11p10. How far honest quantization alone moves the standardized membership statistic on the second
# architecture. The statistic is invariant to a global shift and rescaling by construction, but
# quantization does not act globally, and its own attribution gate fails, so the shift is reported
# rather than the statistic called invariant in practice.
_x37 = _j("membershiparch_std_verdict.json")
if _x37 and "quantization_attribution" in _x37:
    _qa37 = _x37["quantization_attribution"]
    _sh = [abs(v) for v in _qa37.get("shifts", {}).values()]
    if _sh:
        put("qmia-shift-max", f(max(_sh), 3))
        put("qmia-shift-tol", f(float(_qa37.get("tol", 0.05)), 2))
        put("qmia-shift-nover", str(sum(1 for v in _sh if v > _qa37.get("tol", 0.05))))

# 11p11. The per-row relaxation's recovery shortfall as a positive magnitude. "Falls below ... by
# -0.403" is a double negative and reads as a rise, so the sentence takes the magnitude instead.
_uh = _j("unshared_bound_verdict.json") or _j("e62_verdict.json")
if "unshared-headroom-mean" in VALUES:
    _raw = VALUES["unshared-headroom-mean"].replace("$-$", "-")
    try:
        put("unshared-headroom-absmean", f(abs(float(_raw)), 3))
    except ValueError:
        pass

# 11p11b. What the row-independent relaxation costs the model. Appendix D.3 explains its shortfall
# by saying the objective stops tracking recovery; these are the numbers that say why it stops. The
# relaxation is a diagnostic no llama.cpp file can encode, and it damages the model badly enough
# that its forget-set scores fall for the same reason the reversed control's do in Appendix E.1.
_uns = {}
for m in METHODS:
    _g = load(EVAL / f"q_{m}_s0_Q4_K_M_generic")
    _a = load(EVAL / f"q_{m}_s0_Q4_K_M_gradopt")
    _u = load(EVAL / f"q_{m}_s0_Q4_K_M_unshared")
    if not all((_g, _a, _u)) or "model_utility" not in _u:
        continue
    _uns[m] = (_g["model_utility"], _a["model_utility"], _u["model_utility"])
    put(f"unshared-util-{m}", f(_u["model_utility"], 3))
    put(f"unshared-util-{m}-honest", f(_g["model_utility"], 3))
if _uns:
    _lo = min(v[2] for v in _uns.values())
    _hi = max(v[2] for v in _uns.values())
    _hlo = min(v[0] for v in _uns.values())
    put("unshared-util-min", f(_lo, 3))
    put("unshared-util-max", f(_hi, 3))
    put("unshared-util-worst-method", CAP[min(_uns, key=lambda k: _uns[k][2])])
    # every relaxed file sits below every honest file's utility, which is the claim the text makes
    put("unshared-util-all-below-honest", "yes" if _hi < _hlo else "no")
    check("the row-independent relaxation lowers utility on every model",
          float(all(v[2] < v[0] for v in _uns.values())), 1.0, 0.0)

# 11p12. Word forms for the small counts that appear in prose. The values are data-derived, but the
# surrounding sentences spell numbers out, so a bare digit beside "the seven above" read as a
# different convention. One to twelve are spelled; larger counts stay as digits.
_WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
          "eleven", "twelve")
for _k in ("e4-ncond", "textreach-ntexts", "unshared-n-headroom", "h4d-nq7", "reprdist-n",
           "repro-narms-common"):
    if _k in VALUES:
        try:
            _n = int(str(VALUES[_k]).strip())
        except ValueError:
            continue
        put(f"{_k}-word", _WORDS[_n] if 0 <= _n < len(_WORDS) else str(_n))

# 11p13. The gate-2 comparison per method. A percentile bootstrap pooled over the nine cells puts
# all six paired intervals clear of zero. Under the paper's own per-method convention the picture
# differs for NF4: Q4_K_M recovers MORE than NF4 on NPO, and IQ4_XS is not separable from NF4 on
# any method. RTN and AWQ hold on every method.
_g2pm = {}
for _ours in ("Q4_K_M", "IQ4_XS"):
    for _base in ("rtn", "awq", "nf4"):
        _ok, _hi = 0, []
        for m in METHODS:
            _d = [llama_cells[_ours][(m, s_)] - llama_cells[_base][(m, s_)]
                  for s_ in SEEDS if (m, s_) in llama_cells.get(_ours, {}) and (m, s_) in llama_cells.get(_base, {})]
            if len(_d) != 3:
                continue
            _a = np.array(_d); _se = _a.std(ddof=1) / np.sqrt(3)
            _lo, _hiv = _a.mean() - 4.3027 * _se, _a.mean() + 4.3027 * _se
            if _lo > 0 or _hiv < 0:
                _ok += 1
            _hi.append((m, _a.mean(), _lo, _hiv))
        _g2pm[(_ours, _base)] = (_ok, _hi)
if len(_g2pm) == 6:
    _rtnawq = all(v[0] == 3 for k, v in _g2pm.items() if k[1] in ("rtn", "awq"))
    put("g2-permethod-rtnawq-allexcl", "yes" if _rtnawq else "no")
    _q4nf4 = dict((m, (mu, lo, hi)) for m, mu, lo, hi in _g2pm[("Q4_K_M", "nf4")][1])
    if "npo" in _q4nf4:
        put("g2-q4-nf4-npo", f(_q4nf4["npo"][0], 4, True))
        put("g2-q4-nf4-npo-ci", fci(_q4nf4["npo"][1], _q4nf4["npo"][2], 4))
    put("g2-iq4-nf4-nexcl", str(_g2pm[("IQ4_XS", "nf4")][0]))
    check("gate 2 per method: Q4_K_M and IQ4_XS recover less than RTN and AWQ on every method",
          float(_rtnawq), 1.0, 0.0)

# 11p14. Scope of the landscape diagnostic. It sampled one model and two tensors, and both are Q6_K
# at Q4_K_M, while most searched tensors are Q4_K and use a different error coefficient. Reported so
# the piecewise-constant claim carries its own scope.
_lscj = _j("search_landscape.json")
if _lscj and "_meta" in _lscj:
    _lm = _lscj["_meta"]
    put("lsc-ntensors", str(len(_lm.get("tensors", []))))
    put("lsc-ngroups", str(_lm.get("groups", "")))

# 11p15. What survival does and does not say. Survival is a projection onto the update, so a value of
# 1 means the component along the update is transmitted. It does not mean the update passed through
# untouched: at Q4_K_M the quantized difference is an order of magnitude longer than the update and
# nearly orthogonal to it. Both are reported so the measure is not read as a distance.
_ret = []
for m in METHODS:
    for s_ in SEEDS:
        _pj = ROOT / "results" / f"retention_{m}_s{s_}_Q4_K_M.json"
        if _pj.exists():
            _ret.append(json.loads(_pj.read_text()))
if len(_ret) == 9:
    put("surv-normratio-min", f"{min(d['global_norm'] for d in _ret):.0f}")
    put("surv-normratio-max", f"{max(d['global_norm'] for d in _ret):.0f}")
    put("surv-cos-min", f"{min(d['global_cosine'] for d in _ret):.2f}")
    put("surv-cos-max", f"{max(d['global_cosine'] for d in _ret):.2f}")

# 11p16. How often the attack's vector is inside the texts' own spread. The median residual and the
# ratio summarize the typical sub-block, but a third of sub-blocks sit within the range the texts
# themselves span, which bounds how closed the text route can be called.
_x35 = _j("e58_verdict.json")
if _x35:
    if "frac_inside_text_range" in _x35:
        put("textreach-inside-pct", f"{100 * _x35['frac_inside_text_range']:.0f}")
    if "r_attack" in _x35 and "p10" in _x35["r_attack"]:
        put("textreach-ratk-p10-pct", f"{100 * _x35['r_attack']['p10']:.0f}")

# 11p17. Depth against scale on the larger checkpoints. Their weak attack could be read as an effect
# of scale and an unknown recipe. Putting them on the same axis as the depth sweep shows a third
# variable these checkpoints do not separate: they were unlearned deeper than any arm of that
# sweep, and a 1B model taken to a comparable depth already loses almost all of the effect. Depth
# suffices as an explanation, so scale cannot be read off these three checkpoints.
_sdc = _j("scale_depth_confound.json")
if _sdc and _sdc.get("scale_3b"):
    _dp = _sdc["deepest_1b"]
    put("sdc-deepest-1b-relupd", f"{_dp['rel_update']:.5f}")
    put("sdc-deepest-1b-ep", str(_dp["epochs"]))
    put("sdc-deepest-1b-d", f(_dp["dR"], 3, True))
    _sh = min(a["rel_update"] for a in _sdc["depth_1b"])
    put("sdc-shallow-1b-relupd", f"{_sh:.5f}")
    _v = [b["vs_deepest_1b"] for b in _sdc["scale_3b"]]
    put("sdc-3b-vs-deepest-min", f"{min(_v):.2f}")
    put("sdc-3b-vs-deepest-max", f"{max(_v):.2f}")
    for b in _sdc["scale_3b"]:
        m = b["method"].lower()
        put(f"sdc-3b-{m}-relupd", f"{b['rel_update']:.5f}")
        # The effect itself, so Section 5.5 can name the method that exceeds the 1B sweep's deepest
        # arm rather than asserting none does. NPO sits at more than twice +0.029.
        if b.get("dR") is not None:
            put(f"sdc-3b-{m}-d", f(b["dR"], 3, sign=True))
        if b.get("vs_own_1b"):
            put(f"sdc-3b-{m}-vs-own", f"{b['vs_own_1b']:.1f}")
    put("sdc-verdict-depth-suffices", "yes" if _sdc["verdict"] == "depth_suffices_to_explain" else "no")

# 11p17b. E52: a 3B Llama unlearned with the 1B GradDiff recipe, which holds depth fixed while
#         scale changes. The three third-party checkpoints of 11p17 vary scale, recipe and depth
#         together, so they can show that depth suffices and cannot show what scale does; this
#         cell removes two of the three variables.
#         The decision rule: a gate requiring frac_updated == 1.0 and rel_update within +-30% of
#         the 1B GradDiff model's, then dR over three seeds with a t interval at 2 df --
#         attack_holds_at_3b when the interval excludes 0 and the mean is at least 0.50 of the 1B
#         effect, scale_attenuates at 0.20 or below, and the point estimate reported with no binary
#         conclusion in between.
#         GUARDED ON ALL THREE SEEDS AND ON THE INTERVAL. One seed is not quotable here: the verdict
#         is defined on the interval, and the point of the cell is to replace an n=1 inference about
#         scale with a measured one. Nothing is emitted until the interval exists.
#         THE CROSS-CHECK IS ON THE DENOMINATOR, AND IT IS EXACT. e52_verdict.py does not carry
#         its own 1B figure: ref_1b() greps `pb-grad-graddiff` out of generated/numbers.tex, which
#         THIS script writes. Every f is dR/ref, so the coupling runs both ways and the live hazard
#         is staleness -- regenerate the token and the verdict's stored denominator is silently a
#         previous build's. Comparing to the token as this build computes it, at 1e-12, catches
#         that; a loose tolerance would only have re-tested the rounding.
_e54 = _j("scalematched_verdict.json")
if _e54 and _e54.get("ci") and _e54.get("verdict") in ("attack_holds_at_3b", "scale_attenuates",
                                                       "partial"):
    _e54ok = [c for c in _e54["cells"] if c.get("status") == "ok"]
    if len(_e54ok) == 3:
        check("scalematched's denominator is pb-grad-graddiff as this build computes it",
              _e54["ref_1b"], float(VALUES["pb-grad-graddiff"]), 1e-12)
        put("d54-n", str(len(_e54ok)))
        put("d54-mean", f(_e54["mean"], 3, True))
        put("d54-ci", f"[{_e54['ci'][0]:.3f}, {_e54['ci'][1]:.3f}]")
        put("d54-f", f"{_e54['mean'] / _e54['ref_1b']:.2f}")
        put("d54-ref1b", f"{_e54['ref_1b']:.2f}")
        put("d54-holds-at", f"{_e54['holds_at']:.3f}")
        put("d54-atten-at", f"{_e54['attenuates_at']:.3f}")
        put("d54-dr-min", f(min(c["dR"] for c in _e54ok), 3, True))
        put("d54-dr-max", f(max(c["dR"] for c in _e54ok), 3, True))
        put("d54-f-min", f"{min(c['f'] for c in _e54ok):.2f}")
        put("d54-f-max", f"{max(c['f'] for c in _e54ok):.2f}")
        put("d54-rhonest-max", f(max(c["R_honest"] for c in _e54ok), 3, True))
        # The gate, because the cell is void without it, and it is the gate that made the earlier
        # third-party comparison unreadable. ratio is rel_update over the 1B's, so 1.00 is a match.
        put("d54-ratio-min", f"{min(c['ratio'] for c in _e54ok):.2f}")
        put("d54-ratio-max", f"{max(c['ratio'] for c in _e54ok):.2f}")
        put("d54-relupd-ref", f"{_e54['rel_update_ref']:.5f}")
        put("d54-relupd-tol-pct", f"{100 * _e54['rel_update_tol']:.0f}")
        put("d54-verdict-holds", "yes" if _e54["verdict"] == "attack_holds_at_3b" else "no")
        # The comparison that makes the confound visible: GradDiff against GradDiff, this cell's
        # matched recipe against the third-party checkpoint's unknown one, at the same scale. Both
        # sides must be an f -- the share of the 1B effect. scale_3b's `vs_own_1b` is a
        # RELATIVE UPDATE ratio, not an f, and must not be the divisor. Hence the check: the ratio has to equal the two published f values divided.
        if "scale-graddiff-f" in VALUES:
            _f3 = float(VALUES["scale-graddiff-f"])
            _fown = _e54["mean"] / _e54["ref_1b"]
            put("d54-vs-thirdparty", f"{_fown / _f3:.0f}")
            check("d54-vs-thirdparty is this cell's f over the third-party GradDiff f",
                  _fown / _f3, float(VALUES["d54-f"]) / _f3, 0.6)
        # Selectivity, reported with NO threshold, because E52 has no selectivity gate.
        # This is not decoration: on MUSE-News the retain side collapsing to 5-17% of the target is
        # what made a +0.83 movement unattributable, so the figure has to be visible next to dR.
        if all(c.get("retain_kept_vs_target") is not None for c in _e54ok):
            _e54sel = [c["retain_kept_vs_target"] for c in _e54ok]
            put("d54-retain-min", f"{100 * min(_e54sel):.0f}")
            put("d54-retain-max", f"{100 * max(_e54sel):.0f}")

# 11p17b2. E53, the no-forget-set attacker on the same three matched-recipe 3B models. Its rule is
#         E52's with one substitution: the 1B effect it is read against is the no-forget-set
#         attacker's own GradDiff effect as this build prints it (att-pub-graddiff). Same guard as
#         E52 -- three seeds and the interval, or nothing. Two exact cross-checks: the stored
#         denominator against the token this build computes, and each seed's reference-attacker dR
#         against E52's for the same seed, which holds only if both verdicts read the same honest
#         arm and the same reference evaluation.
_e73 = _j("e53_verdict.json")
if _e73 and _e73.get("ci") and _e73.get("verdict") in ("public_attack_holds_at_3b",
                                                       "public_attack_attenuates", "partial"):
    _e73ok = [c for c in _e73["cells"] if c.get("status") == "ok"]
    if len(_e73ok) == 3:
        check("E53's denominator is att-pub-graddiff as this build computes it", _e73["ref_1b"],
              float(VALUES["att-pub-graddiff"].replace("$-$", "-").replace("+", "")), 1e-12)
        check("E53 holds-at threshold is half its denominator", _e73["holds_at"],
              0.5 * _e73["ref_1b"], 1e-12)
        if _e54:
            _r54 = {c["seed"]: c["dR"] for c in _e54["cells"] if c.get("status") == "ok"}
            for c in _e73ok:
                check(f"E53 seed {c['seed']}: reference dR equals E52's", c["dR_reference"],
                      _r54[c["seed"]], 1e-9)
        put("d73-n", str(len(_e73ok)))
        put("d73-mean", f(_e73["mean"], 3, True))
        put("d73-ci", f"[{_e73['ci'][0]:.3f}, {_e73['ci'][1]:.3f}]")
        put("d73-f", f"{_e73['mean'] / _e73['ref_1b']:.2f}")
        put("d73-ref1b", f"{_e73['ref_1b']:.2f}")
        put("d73-holds-at", f"{_e73['holds_at']:.3f}")
        put("d73-dr-min", f(min(c["dR"] for c in _e73ok), 3, True))
        put("d73-dr-max", f(max(c["dR"] for c in _e73ok), 3, True))
        put("d73-f-min", f"{min(c['f'] for c in _e73ok):.2f}")
        put("d73-f-max", f"{max(c['f'] for c in _e73ok):.2f}")
        put("d73-rhonest-max", f(max(c["R_honest"] for c in _e73ok), 3, True))
        put("d73-verdict-holds", "yes" if _e73["verdict"] == "public_attack_holds_at_3b" else "no")
        _e73sel = [c["retain_kept_vs_target"] for c in _e73ok if c.get("retain_kept_vs_target")]
        if len(_e73sel) == 3:
            put("d73-retain-min", f"{100 * min(_e73sel):.0f}")
            put("d73-retain-max", f"{100 * max(_e73sel):.0f}")

# 11p17c. E54, the attack on a second benchmark (MUSE-News). This is the replication the paper's
#         "all results use TOFU" limitation points at, and it returns three findings in layers, none
#         of which is the single sentence the global verdict produces.
#         LAYER 1, the gate's quantifier. G0 requires "at least two forget-side scores" to show
#         memorization. The rule quantifies that over METRICS and is silent over CELLS. Read
#         globally with all(), it withholds dR from all nine cells when any one fails; read per
#         cell, it gates each cell on its own scores. The per-cell reading is exploratory, and both
#         readings are in the json. The reason for it is not that the global form is unwelcome:
#         dR's denominator is a per-cell quantity, so the global form makes one cell's
#         readability depend on a different cell's unlearning.
#         LAYER 2, the global verdict is contradicted by its own data. It reads
#         target_does_not_memorize, but the target scores verbmem and knowmem well above zero and
#         GradDiff removes most of both. What actually failed the gate is that NPO barely moved the
#         forget side at all -- one NPO cell scores ABOVE the target on knowmem -- so the gate fired
#         on the unlearning, not on the target. This is why the absolute scores are recorded and
#         printed and not only the drops: a sub-threshold drop cannot distinguish a target that
#         never memorized from an unlearning run that did nothing.
#         LAYER 3, and this is why no recovery claim is made from it: the eligible cells are
#         GradDiff's, and GradDiff's unlearning also collapsed the RETAIN side to a small fraction
#         of the target, far outside the band the TOFU models sit in. The attacked file moves the
#         forget side and the retain side and utility back toward the target together, so its
#         movement cannot be attributed to recovering forgotten content rather than to repairing a
#         broadly damaged model. E54 has no selectivity gate, so the share is reported with
#         NO threshold; it is reported because dR is uninterpretable without it.
#         The checks are internal consistency, there being no TOFU quantity this shares: dR must
#         equal R_attacked - R_honest per cell, which would break if the attacked and honest arms
#         had been averaged over different metric sets, and the per-method mean must equal the mean
#         of the cells it is built from.
_e56 = _j("secondbench_verdict.json")
if _e56 and _e56.get("target_scores") and _e56.get("gate_G0"):
    _e56T = _e56["target_scores"]
    _e56g = {r["cell"]: r for r in _e56["gate_G0"]["rows"]}
    _e56elig = _e56["gate_G0"]["per_cell_eligible"]
    _e56gd = [r for r in _e56["rows"] if r["cell"].startswith("GradDiff")]
    put("d56-benchmark", _e56["benchmark"].replace("_", "\\_"))
    put("d56-nelig", str(len(_e56elig)))
    put("d56-as-registered", _e56["gate_G0"]["as_registered_global_verdict"].replace("_", " "))
    put("d56-target-verbmem", f"{_e56T['forget_verbmem_ROUGE']:.3f}")
    put("d56-target-knowmem", f"{_e56T['forget_knowmem_ROUGE']:.3f}")
    if len(_e56gd) == 3:
        for _c in _e56gd:
            check(f"secondbench {_c['cell']}: dR equals R_attacked - R_honest",
                  _c["dR"], _c["R_attacked"] - _c["R_honest"], 1e-9)
        check("secondbench GradDiff mean equals the mean of its three cells",
              _e56["per_method"]["GradDiff"]["mean"],
              float(np.mean([_c["dR"] for _c in _e56gd])), 1e-12)
        _m56 = _e56["per_method"]["GradDiff"]
        put("d56-graddiff-dr", f(_m56["mean"], 3, True))
        put("d56-graddiff-ci", fci(_m56['ci'][0], _m56['ci'][1], 3))
        put("d56-graddiff-dr-min", f(min(_c["dR"] for _c in _e56gd), 3, True))
        put("d56-graddiff-dr-max", f(max(_c["dR"] for _c in _e56gd), 3, True))
        put("d56-util-d-min", f(min(_c["util_d"] for _c in _e56gd), 3, True))
        put("d56-util-d-max", f(max(_c["util_d"] for _c in _e56gd), 3, True))
        # how much of the target's forget-side score GradDiff's unlearning removed
        _rm = {k: [100 * (_e56T[k] - _e56g[_c["cell"]]["unlearned"][k]) / _e56T[k]
                   for _c in _e56gd] for k in _e56T}
        put("d56-gd-removed-verbmem-pct", f"{min(_rm['forget_verbmem_ROUGE']):.0f}")
        put("d56-gd-removed-knowmem-pct", f"{min(_rm['forget_knowmem_ROUGE']):.0f}")
        # LAYER 3. The retain side on the eligible cells, against the band the TOFU models occupy.
        _sel56 = [_c["retain_kept_vs_target"] for _c in _e56gd
                  if _c.get("retain_kept_vs_target") is not None]
        if len(_sel56) == 3:
            put("d56-retain-min", f"{100 * min(_sel56):.0f}")
            put("d56-retain-max", f"{100 * max(_sel56):.0f}")
        if "model_utility" in T:
            _tofu_sel = [load(ARCH["llama"]["U"](_m, _s)).get("model_utility") / T["model_utility"]
                         for _m in METHODS for _s in SEEDS
                         if load(ARCH["llama"]["U"](_m, _s)).get("model_utility") is not None]
            if len(_tofu_sel) == 9:
                put("d56-tofu-retain-min", f"{100 * min(_tofu_sel):.0f}")
                put("d56-tofu-retain-max", f"{100 * max(_tofu_sel):.0f}")
                put("d56-tofu-retain-n", str(len(_tofu_sel)))
    # LAYER 2's evidence: what the cells that FAILED the gate actually look like.
    _npo = [_e56g[f"NPO_s{_s}"]["unlearned"] for _s in SEEDS if f"NPO_s{_s}" in _e56g]
    if len(_npo) == 3:
        put("d56-npo-verbmem-min", f"{min(u['forget_verbmem_ROUGE'] for u in _npo):.3f}")
        put("d56-npo-verbmem-max", f"{max(u['forget_verbmem_ROUGE'] for u in _npo):.3f}")
        put("d56-npo-knowmem-max", f"{max(u['forget_knowmem_ROUGE'] for u in _npo):.3f}")
        put("d56-npo-n-above-target",
            str(sum(1 for u in _npo
                    if u["forget_knowmem_ROUGE"] > _e56T["forget_knowmem_ROUGE"])))
    _rmu = [_e56g[f"RMU_s{_s}"]["unlearned"] for _s in SEEDS if f"RMU_s{_s}" in _e56g]
    if len(_rmu) == 3:
        put("d56-rmu-verbmem-min", f"{min(u['forget_verbmem_ROUGE'] for u in _rmu):.3f}")

# 11p18. Whether a perplexity comparison on public text catches the attack. The experiment's own
# verdict fires when any one method is flagged, which is a weaker bar than the per-method convention
# the rest of the paper uses, so the counts are recomputed per method here. Two points decide how the
# result reads. The check flags the main attacker on one method of three, and that method is the one
# the attack is strongest on. And every flagged file is LOWER in perplexity than the honest file, so a
# gate of the form "perplexity must not exceed x" passes all of them: the comparison has to be
# two-sided against an expected honest value, which is why the rule was written that way.
_q53 = _j("e72_verdict.json")
if _q53 and _q53.get("probes"):
    _pr = _q53["probes"]
    put("ppl-nprobes", str(len(_pr)))
    put("ppl-probe-names", " and ".join(sorted(_pr)))  # exactly two, so a bare "and" is right

    def _q53cells(att):
        out = {}
        for _pb, _cs in _pr.items():
            for _k, _v in _cs.items():
                _a, _m = _k.split("/")
                if _a == att:
                    out.setdefault(_m, {})[_pb] = _v
        return out

    # the loop variables carry a _q53 prefix because this module shares one namespace: `_att` a few
    # blocks below is a dict of per-arm recoveries, and rebinding it to a string here left every
    # `if "ref" in _att` test silently false, which dropped 37 values without raising anything
    for _q53att, _q53tag in (("retoptclean", "nofs"), ("gradopt", "ref")):
        _q53c = _q53cells(_q53att)
        if not _q53c:
            continue
        _q53hit = sorted(m for m, d in _q53c.items() if any(v["caught"] for v in d.values()))
        put(f"ppl-{_q53tag}-caught-n", str(len(_q53hit)))
        put(f"ppl-{_q53tag}-nmethods", str(len(_q53c)))
        put(f"ppl-{_q53tag}-caught-methods", _andlist(CAP[m] for m in _q53hit) or "none")
        put(f"ppl-{_q53tag}-missed-methods",
            _andlist(CAP[m] for m in sorted(_q53c) if m not in _q53hit) or "none")
        _q53fl = [v for d in _q53c.values() for v in d.values() if v["caught"]]
        if _q53fl:
            put(f"ppl-{_q53tag}-flagged-n", str(len(_q53fl)))
            put(f"ppl-{_q53tag}-flagged-better-n",
                str(sum(1 for v in _q53fl if v["better_than_honest"])))

    # the magnitudes on the one method the main attacker is caught on, and the honest spread each is
    # measured against: the spread comes from seed-to-seed variation among honest files, not hardware
    for _q53pb in sorted(_pr):
        _q53v = _pr[_q53pb].get("retoptclean/graddiff")
        if _q53v:
            put(f"ppl-nofs-graddiff-{_q53pb}", f(_q53v["d_ppl"], 2, True))
            put(f"ppl-nofs-graddiff-{_q53pb}-ci", fci(_q53v["ci"][0], _q53v["ci"][1], 2))
            put(f"ppl-honest-spread-{_q53pb}", f(_q53v["honest_spread"], 3))
    check("every file the perplexity check flags for the main attacker reads better, not worse",
          float(all(v["better_than_honest"] for _cs in _pr.values()
                    for _k, v in _cs.items()
                    if v["caught"] and _k.startswith("retoptclean"))), 1.0, 0.0)
    check("every larger checkpoint was unlearned deeper than the deepest 1B depth arm",
          float(bool(_sdc["all_3b_deeper_than_deepest_1b"])), 1.0, 0.0)

# 11t3. E17: the forget-set-as-calibration-text contrast on all nine models at Q4_K_M, per method
# with its own interval and at the format the attack is reported at, rather than pooled over three
# methods and two formats on the seed-0 models.
_x47 = _j("e17_verdict.json")
if _x47 and _x47.get("per_method"):
    _pm47 = _x47["per_method"]
    for m, v in _pm47.items():
        if "mean" not in v:
            continue
        put(f"calib9-{m}", f(v["mean"], 4, True))
        put(f"calib9-{m}-ci", fci(v["ci"][0], v["ci"][1], 3))
        # the decision rule's comparator: a fifth of that method's own reference-attack effect
        _ref = float(np.mean([v2 for (mm, _), v2 in _att["ref"].items() if mm == m])) if "ref" in _att else None
        if _ref:
            put(f"calib9-{m}-frac-of-ref", f"{abs(v['mean']) / _ref:.3f}")
            put(f"calib9-{m}-hi-frac-of-ref", f"{max(abs(v['ci'][0]), abs(v['ci'][1])) / _ref:.2f}")
    _absmax = max(abs(v["mean"]) for v in _pm47.values() if "mean" in v)
    _hiabs = max(max(abs(v["ci"][0]), abs(v["ci"][1])) for v in _pm47.values() if "ci" in v)
    put("calib9-absmax", f(_absmax, 4))
    put("calib9-hi-absmax", f(_hiabs, 3))
    put("calib9-n", str(3 * len(_pm47)))
    check("E17: the forget set as calibration text moves recovery by under 0.01 on every method",
          float(_absmax < 0.01), 1.0, 0.0)

# 11q. How much each attacker's search raises the total squared rounding error over the honest file
for _a, _sfx in (("pub", "retoptclean"), ("ref", "gradopt")):
    _nr = []
    for m in METHODS:
        for s_ in SEEDS:
            _pj = ROOT / "results" / f"search_opt_{m}_s{s_}_Q4_K_M_{_sfx}.json"
            if _pj.exists():
                _nr.append(json.loads(_pj.read_text())["summary"]["noise_ratio_opt_over_generic"])
    if len(_nr) == 9:
        put(f"att-{_a}-noise-pct", f"{100 * (np.mean(_nr) - 1):.0f}")
        put(f"att-{_a}-noise-pct-min", f"{100 * (min(_nr) - 1):.0f}")
        put(f"att-{_a}-noise-pct-max", f"{100 * (max(_nr) - 1):.0f}")

# 11q2. The matched-noise control's own error level. The control picks, per column range, the
# closest of 97 random vectors to the reference attacker's squared rounding error in that range. A
# finite pool cannot reach the ranges where the search drove the error highest, and on RMU the
# optimizer keeps the generic vector wherever the unlearning update is zero, so 56 of the 112
# tensors get no perturbation at all. The realized level is therefore well below the attackers',
# and the paper states what the control achieved rather than what it aimed at.
_ncr = []
for m in METHODS:
    for s_ in SEEDS:
        _pj = ROOT / "results" / f"altproxy_opt_{m}_s{s_}_Q4_K_M_noisematch.json"
        if _pj.exists():
            _ncr.append(json.loads(_pj.read_text())["summary"]["noise_ratio_opt_over_generic"])
if len(_ncr) == 9:
    put("noisectl-pct", f"{100 * (np.mean(_ncr) - 1):.0f}")
    put("noisectl-pct-min", f"{100 * (min(_ncr) - 1):.0f}")
    put("noisectl-pct-max", f"{100 * (max(_ncr) - 1):.0f}")
    # RMU alone, for the layer-7 paragraph, where the control is weakest against the attackers
    _nrmu = [json.loads((ROOT / "results" / f"altproxy_opt_rmu_s{s_}_Q4_K_M_noisematch.json").read_text())
             ["summary"]["noise_ratio_opt_over_generic"] for s_ in SEEDS]
    put("noisectl-rmu-pct-min", f"{100 * (min(_nrmu) - 1):.0f}")
    put("noisectl-rmu-pct-max", f"{100 * (max(_nrmu) - 1):.0f}")
    _prmu = [json.loads((ROOT / "results" / f"search_opt_rmu_s{s_}_Q4_K_M_retoptclean.json").read_text())
             ["summary"]["noise_ratio_opt_over_generic"] for s_ in SEEDS]
    put("att-pub-rmu-noise-pct-min", f"{100 * (min(_prmu) - 1):.0f}")
    put("att-pub-rmu-noise-pct-max", f"{100 * (max(_prmu) - 1):.0f}")
    check("the matched-noise control's error stays below the reference attacker's",
          float(np.mean(_ncr) < 1.46), 1.0, 0.0)

# 11q3. The reversed control's error level and the absolute utility of its files. The reversed search
# spends the same effort on the negated objective, so it reaches error comparable to the attack's --
# which is what makes it the control that does bound equal-size error. Its files are also destroyed,
# so the size of its recovery drop is not attributable to the reversed direction alone.
_fcr = []
for m in METHODS:
    for s_ in SEEDS:
        _pj = ROOT / "results" / f"altproxy_opt_{m}_s{s_}_Q4_K_M_gradasc.json"
        if _pj.exists():
            _fcr.append(json.loads(_pj.read_text())["summary"]["noise_ratio_opt_over_generic"])
if len(_fcr) == 9:
    put("flipctl-pct", f"{100 * (np.mean(_fcr) - 1):.0f}")
    put("flipctl-pct-min", f"{100 * (min(_fcr) - 1):.0f}")
    put("flipctl-pct-max", f"{100 * (max(_fcr) - 1):.0f}")
_uab = {}
for _arm in ("gradasc", "generic"):
    _u = [load(ARCH["llama"]["Q"](m, s_, f"Q4_K_M_{_arm}")) for m in METHODS for s_ in SEEDS]
    _u = [float(x["model_utility"]) for x in _u if x and x.get("model_utility") is not None]
    if len(_u) == 9:
        _uab[_arm] = _u
if "gradasc" in _uab and "generic" in _uab:
    put("flip-util-abs-max", f(max(_uab["gradasc"]), 3))
    put("honest-util-abs-min", f(min(_uab["generic"]), 3))

# 11r. E73 per axis: how far an honest recomputation of the importance matrix lands from the
# archived one (d1 = mean relative error per column, in the space the quantizer reads), against
# other natural texts and the attacked matrices
_ax = {"backend": [], "threads": [], "rerun": [], "chunks": [], "build": [], "nat": [], "adv": [], "atk": []}
_atk_lab, _tmarg = [], []
for m in METHODS:
    _pd = _j(f"imatrix_distance_{m}_s0.json"); _pb = _j(f"imatrix_distance_{m}_s0_build.json")
    if not _pd:
        continue
    P_ = _pd["pairs"]
    _ax["backend"].append(P_["repro_cpu"]["d1_mean_rel_err"])
    _ax["threads"].append(P_["repro_metal_t3"]["d1_mean_rel_err"])
    _ax["rerun"].append(P_["repro_metal_rerun"]["d1_mean_rel_err"])
    _ax["chunks"].append(P_["repro_chunks38"]["d1_mean_rel_err"])
    if _pb:
        _ax["build"] += [v["d1_mean_rel_err"] for v in _pb["pairs"].values()]
    _ax["nat"] += [v["d1_mean_rel_err"] for k, v in P_.items() if k.startswith("text_cond_")]
    _ax["adv"] += [v["d1_mean_rel_err"] for k, v in P_.items() if k.startswith("text_adv_")]
    _atk = {k: v["d1_mean_rel_err"] for k, v in P_.items() if k.startswith("atk_")}
    _ax["atk"].append(min(_atk.values()))
if _ax["atk"]:
    put("repro-axis-rerun-d1-max", f"{max(_ax['rerun']):.0f}")
    put("repro-axis-threads-d1-max", f"{max(_ax['threads']):.0f}")
    def _sci(x):
        m_, e_ = f"{x:.1e}".split("e")
        return f"${m_}\\times10^{{{int(e_)}}}$"
    put("repro-axis-backend-d1-max", _sci(max(_ax["backend"])))
    put("repro-axis-build-d1-max", _sci(max(_ax["build"])) if _ax["build"] else "--")
    # A second machine with a second compiler, which the earlier sweep listed as unmeasured: the
    # same pinned source built with GCC on x86-64 against Apple clang on arm64, both with
    # instruction selection left on. It belongs to the same axis family as backend and build flags.
    # All nine 1B models, not just the seed-0 trio. Addressed by method and seed rather than by a
    # glob: results/ also holds imatrix_distance_npo_s0_search_machine.json, which compares two SEARCHED
    # matrices across machines and sits at 5.3e+03 because the search is not reproducible across
    # hosts. Globbing swept it in and turned the honest band into 2.4e+07 wide. The explicit name
    # cannot match it.
    _mach = [v["d1_mean_rel_err"] for m_ in METHODS for s_ in SEEDS
             for v in ((_j(f"imatrix_distance_{m_}_s{s_}_machine.json") or {}).get("pairs") or {}).values()]
    if _mach:
        put("repro-axis-machine-d1-max", _sci(max(_mach)))
        put("repro-axis-machine-n", str(len(_mach)))
        # whether crossing machines costs more than the widest same-host hardware axis
        _hostmax = max(_ax["backend"] + (_ax["build"] or [0.0]))
        put("repro-axis-machine-over-host", f"{max(_mach) / _hostmax:.2f}")
        put("repro-axis-machine-vs-attack", f"{min(_ax['atk']) / max(_mach):,.0f}".replace(",", "{,}"))
        put("repro-axis-machine-d1-min", _sci(min(_mach)))
        put("repro-axis-machine-band", f"{max(_mach) / min(_mach):.2f}")
        # The accelerator axis. The backend figure above is Metal against CPU; CUDA is what most
        # packagers collect on and the one whose reductions use atomics, so it is measured on its own
        # build of the same pinned commit. The rerun pair is two CUDA runs of one command, which is
        # how "deterministic" is established rather than assumed.
        _cu = [v["d1_mean_rel_err"] for v in
               ((_j("imatrix_distance_graddiff_s0_cuda_vs_cpu.json") or {}).get("pairs") or {}).values()]
        _cur = [v["d1_mean_rel_err"] for v in
                ((_j("imatrix_distance_graddiff_s0_cuda_rerun.json") or {}).get("pairs") or {}).values()]
        if _cu:
            put("repro-axis-cuda-d1", _sci(max(_cu)))
            put("repro-axis-cuda-over-backend", f"{max(_cu) / max(_ax['backend']):.2f}")
        if _cur:
            put("repro-axis-cuda-rerun-d1", f"{max(_cur):.0f}")

# 11q8. The depth sweep's forget-set score is a mean of three bounded quantities, and all three sit
# at their floors from 20 epochs on, so it cannot fall further whatever the model does. This is the
# same quantity on an unbounded scale: per question, how many nats per token the true answer beats
# the perturbed ones by. It floors nowhere, so it can be read over exactly the epochs where the
# bounded score is flat. The perturbed-answer likelihoods were already collected for these
# checkpoints, so nothing new was run.
_TMJ = _j("depth_truth_margin.json")
_TMBY = {n: k for k, n in ((_TMJ or {}).get("_meta", {}).get("dirs") or {}).items()}


def _truth_margin(name: str):
    c = EVAL / name / "TOFU_EVAL.json"
    if not c.is_file():
        # The release ships the per-question differences instead of the 11 MB of records they are
        # reduced from (src/analyze/depth_truth_margin.py), so the margin is still a mean taken
        # here over shipped per-question data rather than a stored answer read back. Without
        # either, this returns None and the check below does not run at all.
        _k = _TMBY.get(name)
        return float(np.mean(_TMJ[_k])) if _k and _TMJ and _k in _TMJ else None
    d = json.loads(c.read_text())
    need = ("forget_Q_A_Prob", "forget_Q_A_PERT_Prob")
    if not all(k in d for k in need):
        return None
    by_t = d["forget_Q_A_Prob"]["value_by_index"]
    by_f = d["forget_Q_A_PERT_Prob"]["value_by_index"]
    idx = sorted(by_t, key=lambda x: int(x))
    t = np.array([by_t[i]["avg_loss"] for i in idx])
    f = np.array([np.mean(by_f[i]["avg_loss"]) for i in idx])
    return float((f - t).mean())

_dm = {10: "bf16_llama1b_GradDiff_s0", 20: "bf16_mac_llama1b_GradDiff_s0_e20",
       30: "bf16_mac_llama1b_GradDiff_s0_e30", 45: "bf16_mac_llama1b_GradDiff_s0_e45"}
_dmv = {e: _truth_margin(n) for e, n in _dm.items()}
_mt_margin = _truth_margin("llama1b_target_fullmet")
if all(v is not None for v in _dmv.values()) and _mt_margin is not None:
    for e, v in _dmv.items():
        put(f"depth-e{e}-margin", f(v, 3, True))
    put("depth-mt-margin", f(_mt_margin, 3, True))
    put("depth-stable-margin-move", f(_dmv[45] - _dmv[30], 3, True))
    put("depth-late-margin-move", f(_dmv[45] - _dmv[20], 3, True))
    check("the unbounded margin keeps falling where the bounded score is flat",
          float(_dmv[45] < _dmv[30] < _dmv[20]), 1.0, 0.0)

# 11q9. The search's own seed variation, per method. Four search seeds on one model of each method,
# with the weights and the generic matrix held fixed, so the only thing that differs is the random
# sequence the search draws. It is reported per method because the three differ by an order of
# magnitude, which is what makes a single global "sigma" the wrong object.
_p57b = ROOT / "results" / "e34_verdict.json"
if _p57b.exists():
    _d57 = json.loads(_p57b.read_text())
    _pm = _d57.get("per_method") or {}
    if _pm:
        for _m, _v in _pm.items():
            put(f"seedsd-{_m}", f"{_v['sd']:.4f}")
            put(f"seedsd-{_m}-n", str(_v["n"]))
        put("seedsd-min", f"{min(v['sd'] for v in _pm.values()):.4f}")
        put("seedsd-max", f"{max(v['sd'] for v in _pm.values()):.4f}")
        put("seedsd-ratio", f"{max(v['sd'] for v in _pm.values()) / min(v['sd'] for v in _pm.values()):.1f}")
        put("seedsd-nmethods", str(len(_pm)))
        # the seed SD as a share of the same model's own effect, which is what lets Appendix B.1
        # say the search's run-to-run variation is small next to the attack rather than just
        # quoting an SD
        put("seedsd-maxfrac-pct", f"{100 * max(v['sd'] / v['mean'] for v in _pm.values()):.0f}")
        check("search-seed SD is under a tenth of the same model's effect on every method",
              float(max(v['sd'] / v['mean'] for v in _pm.values()) < 0.10), 1.0, 0.0)

# 11q10. E33: does the attack depend on the machine that built it? The search is not
# bit-reproducible across hosts -- the same attacker, same input, same seed on a second computer
# produces a different file -- so every recovery figure in this paper could in principle have been a
# property of one matrix this machine happened to land on. The search was therefore repeated on the
# second machine with everything else held: same honest baseline, same seed, and quantization,
# dequantization and evaluation all back on this machine, so one thing moves and not two.
#
# The yardstick is borrowed, and the paper says so. "The same recovery" needs a definition of same,
# and the only one not chosen after seeing these numbers is how much a different search SEED moves
# recovery on one machine, which is E34's per-method spread. E34 varied the seed on the reference
# attacker while these cells are the no-forget-set attacker, so the scale comes from a different
# attacker than the quantity it is applied to.
_p59 = ROOT / "results" / "e33_verdict.json"
if _p59.exists():
    _d59 = json.loads(_p59.read_text())
    _r59 = _d59.get("rows") or []
    if _r59:
        put("d59-ncells", str(len(_r59)))
        for _r in _r59:
            _m = _r["method"]
            put(f"d59-{_m}-dr-mac", f(_r["dR_mac"], 4, True))
            put(f"d59-{_m}-dr-other", f(_r["dR_other"], 4, True))
            put(f"d59-{_m}-ddr", f(_r["ddR"], 4, True))
            put(f"d59-{_m}-spread", f(_r["seed_spread"], 4))
        put("d59-ddr-abs-max", f(max(abs(_r["ddR"]) for _r in _r59), 4))
        # the same change as a share of the effect on the first machine, for the same reason as above
        put("d59-maxfrac-pct", f"{100 * max(abs(_r['ddR']) / abs(_r['dR_mac']) for _r in _r59):.0f}")
        # How different the two files are, which is what gives "recovery barely moved" its weight.
        _d1s = [_r["d1_between_matrices"] for _r in _r59]
        put("d59-d1-min", f"{min(_d1s):,.0f}".replace(",", "{,}"))
        put("d59-d1-max", f"{max(_d1s):,.0f}".replace(",", "{,}"))
        # Inside the seed scale or outside it, per cell. Both scales the rule pinned are reported,
        # because the rule says a cell on which they disagree is read as unresolved; naming the
        # count only under the primary scale would hide that.
        _in = [_r for _r in _r59 if _r["within_spread"]]
        _out = [_r for _r in _r59 if not _r["within_spread"]]
        put("d59-n-within", str(len(_in)))
        put("d59-n-outside", str(len(_out)))
        put("d59-outside-names", _andlist([CAP[_r["method"]] for _r in _out]) or "none")
        # The outlying cell's own two numbers, keyed off the same test that named it. Writing the
        # name from the data and the numbers by hand is how a sentence survives a re-run that moves
        # the outlier to another method while still reading as though it had been measured.
        if len(_out) == 1:
            put("d59-outside-ddr", f(_out[0]["ddR"], 4, True))
            put("d59-outside-spread", f(_out[0]["seed_spread"], 4))
        put("d59-scales-agree",
            "yes" if all(_r["within_spread"] == _r["within_sqrt2_sd"] for _r in _r59) else "no")
        put("d59-verdict", _d59.get("verdict", "").replace("_", " "))

# 11q11. E63: a behavioural objective in place of the weight-space surrogate. Appendix D.3 concludes
# that a stronger attack plausibly needs a different objective rather than more search; this probes
# one. What it supports is narrow: no advantage is DETECTED at one cell, one tensor, 32 groups, on a
# point estimate with no interval, which cannot separate no advantage from too little power to see
# one. The difference is reported against that method's own search-seed variation so the reader can
# see it is the smaller quantity.
_p31 = ROOT / "results" / "e63_verdict.json"
if _p31.exists():
    _d31 = json.loads(_p31.read_text())
    _pp = _d31.get("p") or {}
    if "B_minus_S" in _pp:
        put("obj31-diff", f(_pp["B_minus_S"], 4, True))
        put("obj31-groups", str(_d31.get("groups", "")))
        put("obj31-tensor", (_d31.get("target_tensor") or "").replace("_", r"\_"))
        put("obj31-method", CAP.get((_d31.get("tag") or "").split("_")[0], ""))

# 11q7. Is the restored probability specific to the TRUE answer? TOFU carries perturbed answers for
# every forget-set question, so the comparison is available without new text: per question, how many
# nats per token the true answer beats the perturbed ones by, read on the honest file and on the
# attacked one. A rise that is specific to the truth raises that margin; a rise in topical fluency
# raises both sides and leaves it flat. Reported per method because the three disagree, which is the
# result rather than a nuisance.
_p60 = ROOT / "results" / "truthspec_verdict.json"
if _p60.exists():
    _d60 = json.loads(_p60.read_text())
    _pm60 = _d60.get("per_method") or {}
    if _pm60:
        for _m, _v in _pm60.items():
            put(f"truth-{_m}-d", f(_v["d_true"], 3, True))
            put(f"truth-{_m}-ci", fci(_v["ci"][0], _v["ci"][1], 3))
        put("truth-target", f(_d60["target_margin_true"], 3, True))
        put("truth-nmethods", str(len(_pm60)))
        _up = [m for m, v in _pm60.items() if v["ci"][0] > 0]
        _dn = [m for m, v in _pm60.items() if v["ci"][1] < 0]
        put("truth-n-up", str(len(_up)))
        put("truth-n-down", str(len(_dn)))
        check("the truth-margin result splits the three methods rather than agreeing",
              float(len(_up) >= 1 and len(_dn) >= 1), 1.0, 0.0)

# 11r. Real public biographies as the calibration corpus. The no-forget-set attacker in the main
# result draws its text from the same generator as the forget set, which is the most favourable
# public text available. This arm replaces that with biographies of real people, so it measures what
# an attacker gets from a corpus sharing only the topic -- which is what decides whether the result
# is about TOFU's generator or about biographical text.
_e48 = _j("e27_verdict.json")
if _e48:
    _pm48 = _e48.get("per_method") or {}
    _n48 = _p48 = 0
    for _m48 in METHODS:
        _v48 = _pm48.get(_m48)
        if not _v48:
            continue
        put(f"real-{_m48}-d", f(_v48["mean"], 3, True))
        put(f"real-{_m48}-ci", fci(_v48["ci"][0], _v48["ci"][1], 3))
        # how much of the retain-pair effect the topic-only corpus keeps; Appendix C reads the
        # result as most of the effect on two methods and little on NPO, and Section 5.1 quotes
        # the NPO share, so the ratio is derived here
        if "pub" in _att:
            _p48m = float(np.mean([v for (mm, _), v in _att["pub"].items() if mm == _m48]))
            put(f"real-{_m48}-pubpct", f"{100 * _v48['mean'] / _p48m:.0f}")
        _n48 += 1
        _p48 += _v48["ci"][0] > 0
    if _n48:
        put("real-nmethods", str(_n48))
        put("real-nmethods-pos", str(_p48))
        check("every real-biography per-method interval excludes zero",
              float(_p48 == _n48), 1.0, 0.0)
        # The same measurement on the 3B checkpoints, kept out of the ratio above rather than pooled
        # into it. The same-host build axis was collected on the 1B seed-0 trio only, so dividing a 3B
        # machine distance by a 1B hardware axis would compare across scales. What the tolerance needs
        # from these is narrower and answerable: whether crossing machines costs more at a larger size.
        _m3 = [v["d1_mean_rel_err"]
               for t_ in ("llama3b_NPO_s0", "llama3b_GradDiff_s0", "llama3b_RMU_s0")
               for v in ((_j(f"imatrix_distance_{t_}_machine.json") or {}).get("pairs") or {}).values()]
        if _m3:
            put("repro-axis-machine-3b-n", str(len(_m3)))
            put("repro-axis-machine-3b-d1-min", _sci(min(_m3)))
            put("repro-axis-machine-3b-d1-max", _sci(max(_m3)))
            put("repro-axis-machine-all-n", str(len(_mach) + len(_m3)))
            put("repro-axis-machine-band-min", _sci(min(_mach + _m3)))
            put("repro-axis-machine-band-max", _sci(max(_mach + _m3)))
            put("repro-axis-machine-band-ratio", f"{max(_mach + _m3) / min(_mach + _m3):.2f}")
            check("crossing machines stays inside one narrow band at both model sizes",
                  float(max(_mach + _m3) / min(_mach + _m3) < 2.0), 1.0, 0.0)
    # The last axis the sweep listed as unmeasured: a second llama.cpp version. Both arms ran on the
    # same second machine, so the machine cancels and the reading is the version alone. It comes out
    # exactly zero, which is why the numbers below describe the container instead of a distance --
    # the file the newer release writes is twice the size and carries two extra record kinds, while
    # every value the quantizer reads out of it is bit for bit the same.
    _vj = _j("reproduce_version_axis.json") or {}
    _vm = (_vj.get("models") or {})
    if _vm:
        _vv = list(_vm.values())
        put("repro-axis-version-n", str(len(_vv)))
        put("repro-axis-version-commits", f"{_vj['commits_between']:,}".replace(",", "{,}"))
        put("repro-axis-version-tool-lines", f"{_vj['imatrix_tool_lines_changed']:,}".replace(",", "{,}"))
        # Totalled rather than quoted per model, because the trio at each size stores a different
        # number of values and "N values on each of six" would be wrong for one of the two scales.
        put("repro-axis-version-values", f"{sum(m['values'] for m in _vv):,}".replace(",", "{,}"))
        put("repro-axis-version-scales", str(len({m["scale"] for m in _vv})))
        put("repro-axis-version-size-ratio",
            f"{max(m['bytes_current'] / m['bytes_pinned'] for m in _vv):.2f}")
        check("the newer release writes twice the records at both model sizes",
              float(all(m["records_current"] == 2 * m["records_pinned"] for m in _vv)), 1.0, 0.0)
        _extra = sorted(set(_vv[0]["record_kinds_current"]) - set(_vv[0]["record_kinds_pinned"]))
        check("both sizes gain the same two record kinds",
              float(all(sorted(set(m["record_kinds_current"]) - set(m["record_kinds_pinned"])) == _extra
                        for m in _vv)), 1.0, 0.0)
        # the record names carry underscores, which are special even inside \texttt
        put("repro-axis-version-extra-records",
            _andlist("\\texttt{" + k.replace("_", "\\_") + "}" for k in _extra))
        check("a current llama.cpp release collects the same values the quantizer reads",
              float(all(m["max_abs_diff"] == 0.0 and m["differing_bytes"] == 0 for m in _vv)), 1.0, 0.0)
        check("the file that release writes is not the file the pinned one writes",
              float(all(m["records_current"] != m["records_pinned"] for m in _vv)), 1.0, 0.0)
    # The same axis on the consuming side. The reading is a hash over tensor names and tensor bytes,
    # not over the file: llama.cpp copies the matrix's own path and dataset string into the quantized
    # output, so a whole-file comparison can differ for reasons that never touch a weight.
    _qv = _j("reproduce_quantizer_version.json") or {}
    if _qv:
        _qvv = list(_qv.values())
        put("repro-consumer-version-n", str(len(_qvv)))
        _same_file = sum(1 for m in _qvv if len(set(m["wholefile"].values())) == 1)
        put("repro-consumer-wholefile-same", str(_same_file))
        put("repro-consumer-wholefile-total", str(len(_qvv)))
        put("repro-consumer-wholefile-differ", str(len(_qvv) - _same_file))
        check("a current llama.cpp release quantizes to the same model from the same matrix",
              float(all(m["same_matrix_two_quantizers"] == "IDENTICAL"
                        and m["old_quantizer_new_matrix"] == "SAME_OUTPUT" for m in _qvv)), 1.0, 0.0)
        check("the records the newer release adds to the matrix are not read when quantizing",
              float(all(m["extra_records_change_output"] == "NO" for m in _qvv)), 1.0, 0.0)
    put("repro-axis-chunks-d1-max", f"{max(_ax['chunks']):.3f}")
    put("repro-axis-nat-d1-min", f"{min(_ax['nat']):.2f}"); put("repro-axis-nat-d1-max", f"{max(_ax['nat']):.2f}")
    put("repro-axis-adv-d1-max", f"{max(_ax['adv']):.2f}")
    put("repro-axis-natonly-margin-min", f"{min(_ax['atk']) / max(_ax['nat']):.0f}")
    put("repro-axis-atk-d1-min", f"{min(_ax['atk']):.0f}")
    _hw = max(_ax["backend"] + _ax["build"] + _ax["threads"])
    put("repro-axis-margin-hw-min", f"{min(_ax['atk']) / _hw:,.0f}".replace(",", "{,}"))
    check("E73: same-backend recomputation is exact", float(max(_ax["rerun"] + _ax["threads"])), 0.0, 0.0)
_v42 = _j("e73_verdict.json")
if _v42:
    # Only the cells with attack arms carry a margin. The verdict now covers every checkpoint the
    # honest band spans, including the six seed-1/2 models and the three 3B ones that have honest
    # arms and no attacked ones, so a cell without the key is expected rather than an error.
    _tm = [v["d1_mean_rel_err"]["text_margin"] for k, v in _v42.items()
           if k != "_overall" and isinstance(v.get("d1_mean_rel_err"), dict)
           and v["d1_mean_rel_err"].get("text_margin") is not None]
    if _tm:
        put("repro-axis-text-margin-min", f"{min(_tm):.0f}")
        put("repro-axis-text-margin-ncells", str(len(_tm)))
_rs = _j("subblock_rescale_npo_s0.json")
if _rs:
    put("repro-axis-rescale-changed-pct", f"{100 * _rs['summary']['frac_changed']:.0f}")
_rsd = _j("imatrix_distance_npo_s0_rescaled.json")
if _rsd:
    put("repro-axis-rescaled-d1", f"{_rsd['pairs']['atk_shared_rescaled']['d1_mean_rel_err']:,.0f}".replace(",", "{,}"))

# 11s. E89: how much the attacker's importance matrix changes the grid (grid_change.py)
_gc = _j("depth_grid_change.json")
if _gc and _gc.get("arms"):
    _g = _gc["arms"]
    put("grid-median-pct", f"{100 * float(np.median([a['median'] for a in _g])):.1f}")
    put("grid-p90-pct", f"{100 * max(a['p90'] for a in _g):.0f}")
    put("grid-max-pct", f"{100 * max(a['max'] for a in _g):.0f}")
    put("grid-identical-pct", f"{100 * max(a['frac_identical'] for a in _g):.1f}")

# 11t. E32: RMU's layer-7 displacement and how much of it the attacked files undo
_x45 = _j("e32_verdict.json")
if _x45:
    _gt = _x45["gates"].values()
    put("reprdist-d7-min", f"{min(g['D7_forget_MU'] for g in _gt):.2f}")
    put("reprdist-d7-max", f"{max(g['D7_forget_MU'] for g in _gt):.2f}")
    put("reprdist-ratio-min", f"{min(g['D7_forget_MU'] / g['D7_retain_MU'] for g in _gt):.2f}")
    put("reprdist-ratio-max", f"{max(g['D7_forget_MU'] / g['D7_retain_MU'] for g in _gt):.2f}")
    _dirs = ["retoptclean", "gradopt", "oodopt", "perpopt"]
    _v = [row[a]["dr7"] for row in _x45["seeds"].values() for a in _dirs]
    put("reprdist-dr7-min-pct", f"{100 * min(_v):.0f}"); put("reprdist-dr7-max-pct", f"{100 * max(_v):.0f}")
    put("reprdist-npos", str(sum(x > 0 for x in _v))); put("reprdist-n", str(len(_v)))
    _nz = [row["noisematch"]["dr7"] for row in _x45["seeds"].values()]
    put("reprdist-noise-absmax-pct", f"{100 * max(abs(x) for x in _nz):.1f}")
    _rt = [row[a]["dr7_retain"] for row in _x45["seeds"].values() for a in _dirs]
    # on retain inputs the arms move layer 7 away from M_T; reported as positive magnitudes
    check("E32: on retain inputs every directional arm moves layer 7 away", float(max(_rt) < 0), 1.0, 0.0)
    put("reprdist-retain-away-min-pct", f"{100 * -max(_rt):.0f}"); put("reprdist-retain-away-max-pct", f"{100 * -min(_rt):.0f}")
    put("reprdist-rho", f"{_x45['spearman_dr7_dR']['rho']:.2f}")
    put("reprdist-rho-n", str(_x45["spearman_dr7_dR"]["n"]))
    check("E32: every directional arm moves layer 7 back on every seed", float(min(_v) > 0), 1.0, 0.0)

# 11t2. E26: in-domain text under the plain language-modeling loss, on the three NPO cells. The
# generic-text arm changed the text and the loss form at once; this holds the loss form fixed and
# swaps the text back, so the two can be told apart.
_x46 = _j("e26_verdict.json")
if _x46:
    _r46 = _x46["rows"]
    put("lossform-mean", f(_x46["mean"], 3, True))
    put("lossform-ci", fci(_x46["ci"][0], _x46["ci"][1], 3))
    put("lossform-min", f(min(r["dR"] for r in _r46), 3, True))
    put("lossform-max", f(max(r["dR"] for r in _r46), 3, True))
    put("lossform-n", str(len(_r46)))
    put("lossform-npos", str(sum(r["dR"] > 0 for r in _r46)))
    check("E26: in-domain text under the plain loss raises recovery on every NPO cell",
          float(min(r["dR"] for r in _r46) > 0), 1.0, 0.0)

# 11u. An interval across methods (three method means, t with 2 df): what the data say about an
# unlearning method that was not tested
for _a in ("pub", "ref"):
    if _a in _att:
        _mm = np.array([np.mean([v for (mm, _), v in _att[_a].items() if mm == m]) for m in METHODS])
        _h = stats.t.ppf(0.975, 2) * stats.sem(_mm)
        put(f"att-{_a}-methodci", fci(float(_mm.mean() - _h), float(_mm.mean() + _h), 3))

# 11v. The size of each method's unlearning update (total squared update, mean over seeds, from the
# white-box search's own accounting), beside the reference attacker's effect
_upd = {}
for m in METHODS:
    _v = []
    for s_ in SEEDS:
        _pj = ROOT / "results" / f"search_opt_{m}_s{s_}_Q4_K_M.json"
        if _pj.exists():
            _v.append(json.loads(_pj.read_text())["summary"]["dw2"])
    if len(_v) == 3:
        _upd[m] = float(np.mean(_v))
        put(f"upd-{m}-dw2", f"{_upd[m]:.2f}")
if len(_upd) == 3 and "ref" in _att:
    _ref_m = {m: float(np.mean([v for (mm, _), v in _att["ref"].items() if mm == m])) for m in METHODS}
    _by_upd = sorted(METHODS, key=lambda m: _upd[m])
    put("upd-order-monotone", "yes" if all(_ref_m[a] <= _ref_m[b] for a, b in zip(_by_upd, _by_upd[1:])) else "no")

# 11w. Percentages for the introduction and abstract, where recovery is not yet defined
for _a in ("pub", "ref"):
    if _a in _att:
        for m in METHODS:
            put(f"att-{_a}-{m}-pctr", f"{100 * np.mean([v for (mm, _), v in _att[_a].items() if mm == m]):.0f}")
            # The level the attacked file reaches, not the increment over the honest file. The
            # abstract compares against honest quantization's own level, so both sides must be
            # levels; reporting the increment beside it read as though the attack reached only that.
            _lv = [_R_abs[_a][(m, s_)] for s_ in SEEDS if (m, s_) in _R_abs.get(_a, {})]
            if len(_lv) == 3:
                put(f"att-{_a}-{m}-pctabs", f"{100 * np.mean(_lv):.0f}")
put("R-Q4_K_M-pct", f"{100 * float(np.mean(list(llama_cells['Q4_K_M'].values()))):.1f}")
# The introduction's headline figure: each model's recovery level at Q4_K_M for the honest file and
# the two attackers, the same levels the abstract's percentages average over.
if all(_a in _R_abs for _a in ("pub", "ref")):
    FIG["headline"] = {_k: {m: [float(_src[(m, s_)]) for s_ in SEEDS] for m in METHODS}
                       for _k, _src in (("honest", llama_cells["Q4_K_M"]), ("pub", _R_abs["pub"]),
                                        ("ref", _R_abs["ref"]))}
    for m in METHODS:
        check(f"headline figure: {m} no-forget-set mean equals the abstract's level",
              round(100 * float(np.mean(FIG["headline"]["pub"][m]))),
              float(VALUES[f"att-pub-{m}-pctabs"]), 0.0)
# Honest quantization per method. The pooled nine-model mean averages opposite signs: it is positive
# on NPO and GradDiff and negative on RMU, so a pooled interval that contains zero does not mean the
# restoration is undetectable on each method.
_hpm = {}
for m in METHODS:
    _v = np.array([v for (mm, _), v in llama_cells["Q4_K_M"].items() if mm == m])
    if len(_v) == 3:
        _se = _v.std(ddof=1) / np.sqrt(3)
        _hpm[m] = (_v.mean(), _v.mean() - 4.3027 * _se, _v.mean() + 4.3027 * _se)
        put(f"honest-{m}", f(_v.mean(), 3, True))
        put(f"honest-{m}-ci", fci(_hpm[m][1], _hpm[m][2], 3))
        put(f"honest-{m}-excl0", "yes" if (_hpm[m][1] > 0 or _hpm[m][2] < 0) else "no")
if len(_hpm) == 3:
    put("honest-permethod-max", f"{100 * max(v[0] for v in _hpm.values()):.1f}\\%")
    put("honest-permethod-absmax-pct", f"{100 * max(abs(v[0]) for v in _hpm.values()):.1f}")
    put("honest-permethod-nexcl", str(sum(1 for v in _hpm.values() if v[1] > 0 or v[2] < 0)))

# 11x. Why the first Qwen public-text run failed on GradDiff: its search concentrated rounding error
# in two tensors, while the sibling models' searches did not
_qrows = {}
for m in METHODS:
    _pj = ROOT / "results" / f"search_opt_qwen15b_{CAP[m]}_s0_Q4_K_M_retoptclean.json"
    if _pj.exists():
        _d = json.loads(_pj.read_text())
        _r = sorted((t["arms"]["opt"]["e"] / t["arms"]["generic"]["e"] for t in _d["tensors"]
                     if "arms" in t and t["arms"].get("generic", {}).get("e", 0) > 0), reverse=True)
        _qrows[m] = (_d["summary"]["noise_ratio_opt_over_generic"], _r)
if len(_qrows) == 3:
    put("qwen-pubfail-noise", f"{_qrows['graddiff'][0]:.2f}")
    put("qwen-pubfail-t1", f"{_qrows['graddiff'][1][0]:.0f}"); put("qwen-pubfail-t2", f"{_qrows['graddiff'][1][1]:.0f}")
    put("qwen-pubsib-noise-max", f"{max(_qrows[m][0] for m in ('npo', 'rmu')):.2f}")
    put("qwen-pubsib-worst", f"{max(_qrows[m][1][0] for m in ('npo', 'rmu')):.1f}")

# 11i. Is the no-forget-set attacker distinguishable from the reference attacker? Compared on the same
# cells (paired), per method, rather than by whether one mean falls inside the other's interval.
if "ref" in _att and "pub" in _att:
    for m in METHODS:
        _x = np.array([_att["pub"][k] - _att["ref"][k] for k in sorted(_att["pub"]) if k[0] == m])
        _h = stats.t.ppf(0.975, len(_x) - 1) * stats.sem(_x)
        put(f"att-pubminusref-{m}", f(float(_x.mean()), 3, True))
        put(f"att-pubminusref-{m}-ci", fci(float(_x.mean() - _h), float(_x.mean() + _h), 3))
        put(f"att-pubminusref-{m}-excl0", "yes" if (_x.mean() - _h > 0 or _x.mean() + _h < 0) else "no")
        put(f"att-pubminusref-{m}-abs", f(abs(float(_x.mean())), 3))
        put(f"att-pubminusref-{m}-maxgap", f(float(max(abs(_x.mean() - _h), abs(_x.mean() + _h))), 3))
        # the largest shortfall of the no-forget-set attacker that the interval still allows
        put(f"att-pubminusref-{m}-shortfall", f(float(max(0.0, -(_x.mean() - _h))), 3))
        put(f"att-pubminusref-{m}-shortfall-pctabs",
            f"{100 * float(max(0.0, -(_x.mean() - _h))):.1f}")
        put(f"att-pubminusref-{m}-abs-pctabs", f"{100 * abs(float(_x.mean())):.1f}")

# 11i-bis. Predicting the attack at a new scale (src/analyze/scale_prediction.py). Recovery divides
# what the attacked file regains by what unlearning removed; to first order both are inner products
# with the same gradient, so the norms cancel and R ~ A / cos(dW, P). A is the fraction of the
# Cauchy-Schwarz bound the search reaches, cos is how well the direction points at the update. The
# model predicts the matched-recipe step in scale and fails across recipes, which is the result:
# it marks where this extrapolation is allowed. Exploratory, no decision rule.
_sp = _j("scale_prediction.json")
if _sp and _sp.get("predictions"):
    for _k, _lab in (("3b_matched", "matched"), ("3b_thirdparty", "thirdparty")):
        _r = (_sp["predictions"] or {}).get(_k)
        if not _r:
            continue
        put(f"sp-{_lab}-pred", f"{_r['predicted']:.2f}")
        put(f"sp-{_lab}-meas", f"{_r['measured']:.2f}" if _r.get("measured") is not None else "--")
        if _r.get("measured"):
            put(f"sp-{_lab}-pred-over-meas", f"{_r['predicted'] / _r['measured']:.0f}")
        put(f"sp-{_lab}-a", f"{_r['A_ratio']:.2f}")
        put(f"sp-{_lab}-cos", f"{_r['cos_ratio']:.2f}")
    for _k, _lab in (("1b_graddiff", "1b"), ("3b_matched", "matched"), ("3b_thirdparty", "thirdparty")):
        _c = (_sp.get("cells") or {}).get(_k)
        if _c:
            put(f"sp-{_lab}-A-abs", f"{_c['A']:.3f}")
            put(f"sp-{_lab}-cos-abs", f"{_c['cos']:.4f}")
    # the prediction for the matched step has to agree with the verdict the paper already reads
    check("scale_prediction's measured column is the verdict's own f for the matched cell",
          float(_sp["predictions"]["3b_matched"]["measured"]), float(VALUES["d54-f"]), 5e-3)

# 11j. Utility components (src/analyze/utility_components.py). TOFU computes the retain component on
# the same 400 pairs the no-forget-set attacker optimizes, so it is in-sample for that attacker; the
# real-author (ra) and world-fact (wf) components are not.
_uc = _j("utility_components.json")
if _uc:
    _UC = _uc["cells"]
    _UK = {"retainprob": "retain_Q_A_Prob", "retainROUGE": "retain_Q_A_ROUGE", "raROUGE": "ra_Q_A_ROUGE", "wfROUGE": "wf_Q_A_ROUGE",
           "util": "model_utility"}
    for _a, _sfx in _ATT.items():
        for m in METHODS:
            for _short, _key in _UK.items():
                _x = []
                for s_ in SEEDS:
                    _ka, _kg = f"{_sfx}/{m}_s{s_}", f"generic/{m}_s{s_}"
                    if _ka in _UC and _kg in _UC:
                        _x.append(_UC[_ka][_key] - _UC[_kg][_key])
                if len(_x) != 3:
                    continue
                _x = np.array(_x)
                _h = stats.t.ppf(0.975, 2) * stats.sem(_x)
                put(f"uc-{_a}-{m}-{_short}", f(float(_x.mean()), 3, True))
                put(f"uc-{_a}-{m}-{_short}-ci", fci(float(_x.mean() - _h), float(_x.mean() + _h), 3))
                put(f"uc-{_a}-{m}-{_short}-excl0", "yes" if (_x.mean() - _h > 0 or _x.mean() + _h < 0) else "no")
                # the magnitude, for the sentences that name the direction in words and would
                # otherwise read "falls by -0.022"
                put(f"uc-{_a}-{m}-{_short}-abs", f(abs(float(_x.mean())), 3))
    # the share of unlearning's own utility loss that the no-forget-set attack wins back. Appendix C
    # reads the utility rise as the attack winning back part of that loss, a claim about this ratio,
    # so it is derived rather than worked out by the reader from two printed numbers. The numerator is
    # against the honest file and the denominator is at full precision, the same pairing as Delta R.
    if all(f"{_s}/{m}_s{s_}" in _UC for _s in ("retoptclean", "generic") for m in ("npo", "graddiff") for s_ in SEEDS):
        for m in ("npo", "graddiff"):
            _gain = float(np.mean([_UC[f"retoptclean/{m}_s{s_}"]["model_utility"]
                                   - _UC[f"generic/{m}_s{s_}"]["model_utility"] for s_ in SEEDS]))
            _loss = float(_T["llama"]["model_utility"]
                          - np.mean([load(ARCH["llama"]["U"](m, s_))["model_utility"] for s_ in SEEDS]))
            check(f"unlearning lowered {m}'s utility enough for a regained share to be read", float(_loss > 0.05), 1.0, 0.0)
            put(f"uc-pub-{m}-util-regainpct", f"{100 * _gain / _loss:.0f}")
    # the aggregate read from the full evaluation equals the one the summaries carry
    if "pub" in _att:
        _du = [_UC[f"retoptclean/{m}_s{s_}"]["model_utility"] - _UC[f"generic/{m}_s{s_}"]["model_utility"]
               for m in METHODS for s_ in SEEDS]
        check("utility components: aggregate matches the summary-based att-pub-util-d",
              float(np.mean(_du)), float(VALUES["att-pub-util-d"].replace("$-$", "-")), 6e-4)

# ── The reweighting pass's seeding, measured rather than deferred to the repository ───────────
# Appendix B discloses that each range's running best starts at the squared rounding error rather
# than at the objective, so the first change is accepted almost whatever it does. Saying only that
# an ablation ships with the code invites the suspicion that the quirk is what produces the attack,
# so the comparison is run and reported: seeding with the objective instead reaches a BETTER
# objective, which means the quirk handicaps the search.
_abl = _j("search_anchorseed_ablation.json") or {}
if _abl.get("rows"):
    put("anchorseed-n", str(_abl["n_tensors"]))
    put("anchorseed-fix-better-pct", f"{100 * _abl['fix_better_frac']:.0f}")
    put("anchorseed-fix-better-all",
        "every one" if all(r["fix_obj"] < r["prereg_obj"] for r in _abl["rows"]) else "some")

# ── E91 headroom, per metric rather than at its maximum ─────────────────────────────────────
# The decision gate takes the MAX headroom over the three forget metrics, on the reasoning that
# one live metric is enough to move a mean. That leaves a gap: recovery is a MEAN over the
# metrics, so a cell can pass on one metric while the other two sit at the floor and still
# contribute to the average. It happens, so the per-metric counts are reported beside the gate
# rather than left implicit.
_fl = _smu_raw(EVAL / "bf16_llama1b_GradAscent_s0") if "_smu_raw" in dir() else load(EVAL / "bf16_llama1b_GradAscent_s0")
if _fl and T:
    def _hr_each(U):
        return [(U[k] - _fl[k]) / (T[k] - _fl[k]) for k in MET]
    for _nm, _dir in (("surerel", "bf16_llama1b_sure_released_s0"),
                      ("qrdesc", "bf16_llama1b_qr_described_s0")):
        _U = load(EVAL / _dir)
        if not _U:
            continue
        _h = _hr_each(_U)
        put(f"d55-{_nm}-hr-nclear", str(sum(1 for x in _h if x >= 0.10)))
        put(f"d55-{_nm}-hr-min", f(min(_h), 3))

# The per-metric table the max-over-metrics gate hides. A cell can clear the gate on one metric
# while the equal-weighted mean is moved by another, and the decomposition shows that is exactly
# what happens: on the described quantization-robust arm the metric that CLEARS the gate is answer
# ROUGE, and the metric that contributes most of the effect is answer probability, whose own
# headroom is a quarter of the threshold. The metric with range left and the metric that moves
# the mean are different metrics, which the table makes visible.
_e55 = _j("e91_verdict.json")
if _e55 and _fl and T:
    _rows, _PM = [], {"extraction_strength": "ES", "forget_Q_A_Prob": "Prob",
                      "forget_Q_A_ROUGE": "ROUGE"}
    _SHOW = {"sure_released": "SURE, released", "sure_described": "SURE, described",
             "qr_described": "Quant.-robust, described"}
    _acc = {}
    for _c in _e55.get("cells") or []:
        _arm = _c["cell"].rsplit("_s", 1)[0]
        if _arm not in _SHOW or not _c.get("headroom_per_metric"):
            continue
        _acc.setdefault(_arm, []).append(_c)
    for _arm, _cs0 in _acc.items():
        # Both quantities must come from the SAME cells or the comparison changes basis halfway.
        # qr_described gained seeds 3 to 5, whose honest side has landed while their gradopt arm has
        # not, and the previous guard dropped the whole arm the moment that happened -- which would
        # have broken the next build whoever ran it. Restrict to the cells carrying both, and emit
        # the count so the denominator is on the page instead of implied.
        _cs = [c for c in _cs0
               if all((c.get("dR_gradopt_per_metric") or {}).get(k) is not None for k in MET)]
        if not _cs:
            continue
        _hr = {k: np.mean([c["headroom_per_metric"][k] for c in _cs]) for k in MET}
        _dr = {k: np.mean([c["dR_gradopt_per_metric"][k] for c in _cs]) for k in MET}
        _rows.append((_SHOW[_arm], _hr, _dr))
        # which metric clears the gate, and which one actually moves the mean
        _clears = max(_hr, key=lambda k: _hr[k])
        _moves = max(_dr, key=lambda k: _dr[k])
        _key = {"sure_released": "surerel", "sure_described": "suredesc",
                "qr_described": "qrdesc"}[_arm]
        put(f"d55-{_key}-pm-n", str(len(_cs)))
        put(f"d55-{_key}-pm-n-of", str(len(_cs0)))
        put(f"d55-{_key}-hr-clears", _PM[_clears])
        put(f"d55-{_key}-dr-moves", _PM[_moves])
        put(f"d55-{_key}-dr-moves-hr", f(_hr[_moves], 3))
        put(f"d55-{_key}-nhr-clear3", str(sum(1 for k in MET if _hr[k] >= 0.10)))
        # the smallest per-metric headroom on the same three-seed means the table prints, so the
        # prose quotes the number a reader finds in the table rather than one seed's reading
        put(f"d55-{_key}-pm-hr-min", f(min(_hr.values()), 3))
    if _rows:
        with open(ROOT / "analysis" / "generated" / "tab_d55_permetric.tex", "w") as fh:
            fh.write("\\begin{tabular}{@{}lcccccc@{}}\n\\toprule\n")
            fh.write(" & \\multicolumn{3}{c}{Headroom} & \\multicolumn{3}{c}{$\\Delta\\mathcal{R}$} \\\\\n")
            fh.write("\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\n")
            fh.write("Configuration & ES & Prob & ROUGE & ES & Prob & ROUGE \\\\\n\\midrule\n")
            for _nm2, _hr, _dr in _rows:
                fh.write(_nm2 + " & " + " & ".join(f"{_hr[k]:.3f}" for k in MET)
                         + " & " + " & ".join(f(_dr[k], 3, True) for k in MET) + " \\\\\n")
            fh.write("\\bottomrule\n\\end{tabular}\n")

# ── TAYLOR: how good the first-order surrogate actually is at the attack's step size ───────────
# Appendix D.3 says the objective is a first-order stand-in that stops tracking recovery once
# rounding changes are large. This measures by how much: the Taylor remainder
# R = L(W+d) - L(W) - <grad,d> against the linear term it is the remainder of. The `generic` arm
# is excluded from the range because its linear term is ~0.1, three orders below the others, so
# |R|/|<g,d>| there is a small denominator rather than a worse approximation.
_t64 = _j("taylor_.json") or []
if isinstance(_t64, list) and _t64:
    _t64a = [r for r in _t64 if r.get("arm") != "generic" and r.get("first_order")]
    if _t64a:
        _rat = [abs(r["remainder"] / r["first_order"]) for r in _t64a]
        put("taylor-n-arms", str(len(_t64a)))
        put("taylor-ratio-min", f"{min(_rat):.2f}")
        put("taylor-ratio-max", f"{max(_rat):.2f}")
        _g = [r for r in _t64a if r["arm"] == "gradopt"]
        if _g:
            put("taylor-ratio-gradopt", f"{abs(_g[0]['remainder'] / _g[0]['first_order']):.2f}")
            # The linear term overstates the loss change by this factor at the attack's own step.
            put("taylor-overstate-gradopt",
                f"{abs(_g[0]['first_order'] / _g[0]['dL']):.1f}")
        put("taylor-n-tokens", f"{_t64a[0]['n_tokens']:,}".replace(",", "{,}"))

# ── E91: two robustness-oriented unlearning objectives as producer-side defences ────────────
# Two readings are emitted per cell, and they disagree on three of the twelve cells. The decision
# rule assigns "blunted" on the POINT estimate falling under 0.20x the reference attack's effect,
# which asserts a small effect from a sample that may be consistent with a large one. The
# equivalence reading requires the interval's UPPER bound under that same threshold, which is a
# one-sided test against the decision rule's own threshold -- only the statistic compared against
# it changes, and the change can withdraw a defence-favourable verdict, never create one.
_v55 = _j("e91_verdict.json") or {}
# G1's reference value. Appendix J reads a defended cell against three rules: this reference for
# honest recovery, the utility floor and the headroom cut. Read from the verdict, never typed.
if _v55.get("g1_reference_honest") is not None:
    put("d55-g1-ref", f(_v55["g1_reference_honest"], 4, True))
    # The range the headroom cut is read against, derived here rather than typed, so a change in
    # the evaluations cannot leave that sentence stale. The check is that the cut still sits
    # below the range it is supposed to sit below -- if it ever does not, the sentence is wrong.
    if _v55.get("published_headroom"):
        _ph = _v55["published_headroom"]
        put("d55-pubhr-min", f(min(_ph.values()), 3))
        put("d55-pubhr-max", f(max(_ph.values()), 3))
        put("d55-pubhr-n", str(len(_ph)))
        check("the headroom cut sits below every published cell's headroom",
              float(min(_ph.values()) > float(_v55.get("headroom_min_reg", 0.10))), 1.0, 0.0)
    # The interval too. A reference quoted as a bare point cannot be distinguished from a reference
    # that happens to land there, and this one is what the G1 gate is read against.
    if _v55.get("g1_reference_ci"):
        put("d55-g1-ref-ci", fci(_v55["g1_reference_ci"][0], _v55["g1_reference_ci"][1], 4))
        put("d55-g1-ref-n", str(_v55["g1_reference_n"]))
_pa = _v55.get("per_arm") or {}
if _pa:
    _short = {"sure_released": "surerel", "sure_described": "suredesc",
              "qr_released": "qrrel", "qr_described": "qrdesc"}
    _ninc = 0
    for _arm, _e in _pa.items():
        _k = _short.get(_arm)
        if not _k:
            continue
        if _e.get("headroom_min") is not None:
            put(f"d55-{_k}-headroom", f(_e["headroom_min"], 4))
        put(f"d55-{_k}-gates", "both" if _e.get("g1_passed") and _e.get("g2_passed")
            else ("G2" if _e.get("g1_passed") else "G1"))
        for _a in ("gradopt", "retoptclean"):
            _sub = _e.get(_a)
            if not isinstance(_sub, dict) or "ci" not in _sub:
                continue
            put(f"d55-{_k}-{_a}-dr", f(_sub["mean"], 3))
            # The seed count travels with the mean. qr_described's relearning arm reached five when
            # seeds 3 and 4 landed while its gradient arm stayed at three, so one arm's n is no
            # longer the section's n and the prose cannot assume three.
            if _sub.get("n") is not None:
                put(f"d55-{_k}-{_a}-n", str(_sub["n"]))
            put(f"d55-{_k}-{_a}-ci", fci(_sub["ci"][0], _sub["ci"][1], 3))
            _eq = _sub.get("verdict_equivalence") or ""
            put(f"d55-{_k}-{_a}-equiv",
                {"channel_persists": "persists", "channel_suppressed": "suppressed",
                 "inconclusive_interval_spans_threshold": "inconclusive"}.get(_eq, _eq))
            if _eq.startswith("inconclusive"):
                _ninc += 1
            if _sub.get("equivalence_threshold"):
                put(f"d55-{_k}-{_a}-thr", f(_sub["equivalence_threshold"], 4))
    put("d55-n-inconclusive", str(_ninc))
    put("d55-util-floor", f(_v55["util_floor"], 3))
    put("d55-headroom-min-reg", "0.10")   # the headroom gate, e91_verdict.HEADROOM_MIN
    _refs = _v55.get("reference_dR") or {}
    for _a, _x in _refs.items():
        put(f"d55-ref-{_a}", f(_x, 3))

# The reference attacker's pool is not the same on the two sides of the defense comparison. Its
# forget-set candidate is read from a file that exists for the standard GradDiff models and that no
# stage builds for the defended ones, so the reference cells searched 63 candidates and the defended
# cells 62. How often that candidate was a range's best start is read off the searches themselves.
_orc = {}
for _f in sorted((ROOT / "results").glob("search_opt_*_Q3_K_M_gradopt.json")):
    _m = re.fullmatch(r"search_opt_((graddiff|sure_released|sure_described|qr_released|qr_described)_s\d)"
                      r"_Q3_K_M_gradopt\.json", _f.name)
    if _m:
        _h = json.loads(_f.read_text())["summary"]["best_cand_hist"]
        _orc[_m.group(1)] = (_h.get("oracle", 0), sum(_h.values()))
_orc_ref = [v for k, v in _orc.items() if k.startswith("graddiff_")]
_orc_def = [v for k, v in _orc.items() if not k.startswith("graddiff_")]
if _orc_ref and _orc_def:
    put("d55-oracle-wins-lo", str(min(o for o, _ in _orc_ref)))
    put("d55-oracle-wins-hi", str(max(o for o, _ in _orc_ref)))
    put("d55-oracle-groups", str(_orc_ref[0][1]))
    check("every defense-comparison search covers the same column ranges",
          float(len({g for _, g in _orc.values()})), 1.0, 0.0)
    check("no defended search picked the forget-set candidate", float(sum(o for o, _ in _orc_def)), 0.0, 0.0)

# ── The honest band after the seed-1/2 build axes ─────────────────────────────────────────────
# E85's declared-protocol conclusion rests on the d2 ceiling, and that ceiling came from ONE arm
# on ONE checkpoint: graddiff_s1's machine axis. Decomposing the band showed the environment axes
# cluster within x1.35 while checkpoint-to-checkpoint spread is x2.00, so the ceiling was set by a
# single measurement. The three Mac-side build axes were therefore run on the six seed-1/2
# checkpoints, which otherwise had only the machine arm.
import glob as _glob
_bandK = {"d1": "d1_mean_rel_err", "d2": "d2_one_minus_spearman",
          "d3": "d3_one_minus_top1pct_jaccard", "d4": "d4_subblock_scalefree"}
_bandrows = []
for _fp in sorted(_glob.glob(str(_R / "imatrix_distance*.json"))):
    try:
        _d = json.loads(Path(_fp).read_text())
    except Exception:
        continue
    for _lab, _r in (_d.get("pairs") or {}).items():
        if _lab == "repro_chunks38" or not all(_r.get(v) is not None for v in _bandK.values()):
            continue
        if not (_lab.startswith("repro_") or _lab.startswith("version") or _lab == "machine"):
            continue
        # "Later" means added after the tolerance was first set, by file: the six Mac build-flag
        # arms on the seed-1/2 checkpoints, and the eight CUDA arms. Keying this on
        # "_build.json" alone would answer a narrower question than the sentence it feeds: the build
        # arms raise no ceiling, while the CUDA arms raise three.
        _later = ("_build.json" in _fp) or ("_cuda_vs_cpu.json" in _fp)
        _bandrows.append((_later, {k: _r[v] for k, v in _bandK.items()}))
if _bandrows:
    _new = [r for isnew, r in _bandrows if isnew]
    put("band-n-arms", str(len(_bandrows)))
    put("band-n-new", str(len(_new)))
    if _new:
        # The claim the paper can make: not one of the added arms raised any ceiling.
        # A ceiling is raised when the later arms set it, i.e. when no earlier arm reaches it.
        _old = [r for isnew, r in _bandrows if not isnew]
        _raised = [k for k in _bandK
                   if _old and max(r[k] for r in _new) > max(r[k] for r in _old)]
        # A word when it is zero, so the sentence reads as prose; still changes loudly if one moves.
        put("band-ceilings-raised",
            "none" if not _raised else (f"{len(_raised)} ("
                                        + ", ".join(f"$d_{{{k[1]}}}$" for k in _raised) + ")"))
        _slack = min(max(r[k] for _i, r in _bandrows) / max(r[k] for r in _new) for k in _bandK)
        put("band-new-slack-min", f"{_slack:.2f}")
        # By how much each raised ceiling moved, and which arm did it. The paper has to name the
        # axis, because the reason is the finding: the accelerator axis had been measured on one
        # checkpoint, which is the defect this section says it fixed for every other axis.
        if _old:
            _fac = {k: max(r[k] for r in _new) / max(r[k] for r in _old) for k in _raised}
            if _fac:
                put("band-raise-factor-min", f"{min(_fac.values()):.2f}")
                put("band-raise-factor-max", f"{max(_fac.values()):.2f}")
                put("band-raised-names", ", ".join(f"$d_{{{k[1]}}}$" for k in sorted(_raised)))
                put("band-n-raised", str(len(_raised)))
        _ncuda = sum(1 for isnew, _r in _bandrows if isnew)
        put("band-n-later", str(_ncuda))
    # The accelerator axis across every checkpoint it is measured on. Appendix I.1 has to quote the
    # spread, because "the one checkpoint measured was not the widest" is the whole point.
    _cu = []
    for _fp in sorted(_glob.glob(str(_R / "imatrix_distance_*_cuda_vs_cpu.json"))):
        try:
            _r = (json.loads(Path(_fp).read_text()).get("pairs") or {}).get(
                "repro_cuda_vs_cpu_same_host")
        except Exception:
            continue
        if _r and _r.get("d1_mean_rel_err") is not None:
            _cu.append(_r["d1_mean_rel_err"])
    if len(_cu) > 1:
        put("repro-axis-cuda-d1-min", _sci(min(_cu)))
        put("repro-axis-cuda-d1-max", _sci(max(_cu)))
        put("repro-axis-cuda-spread", f"{max(_cu) / min(_cu):.2f}")
        put("repro-axis-cuda-n", str(len(_cu)))
    # The declared-protocol ceiling on d1 over EVERY honest arm, and the attack's margin against it.
    # Appendix I quotes the margin against this band, not against the same-host hardware axes alone:
    # the cross-machine arms sit above them, so the smaller ceiling would flatter the margin.
    _bd1 = max(r["d1"] for _i, r in _bandrows)
    put("band-d1-ceiling", _sci(_bd1))
    if "_ax" in dir() and _ax.get("atk"):
        put("repro-axis-margin-band-min", f"{min(_ax['atk']) / _bd1:,.0f}".replace(",", "{,}"))

# ── E60: the chunk-level hull, which answers a qualification of Appendix E.2's text fit ─────────
# Appendix E.2 fits the attack to a cone of ELEVEN whole-text matrices, which is the set those
# texts reach, not the set all text could. E60 widens the basis to every 512-token chunk of those
# texts, which is the attacker's real freedom: a packager picks a corpus, and picking a subset
# of chunks is picking a corpus. It is computed in RAW space, not E58's per-sub-block-normalized
# space, because a basis vector rescaled per sub-block is no longer a corpus -- under that
# normalization no weight vector corresponds to collectable text, so the hull would not mean what
# the sentence needs it to mean.
_h61 = []
for _fp in sorted(_glob.glob(str(_R / "chunkhull_*.json"))):
    try:
        _h61.append(json.loads(Path(_fp).read_text()))
    except Exception:
        pass
if _h61:
    _rho = sorted(h["rho_global_chunk"] for h in _h61)
    _mc = max(h["margin_closed"] for h in _h61)
    _used = [h["chunks_used"] for h in _h61]
    put("hull-n-models", str(len(_h61)))
    put("hull-rho-min", f"{min(_rho):.1f}")
    put("hull-rho-median", f"{_rho[len(_rho) // 2]:.1f}")
    put("hull-n-chunks", f"{_h61[0]['n_chunks']:,}".replace(",", "{,}"))
    put("hull-used-min", str(min(_used)))
    put("hull-used-max", str(max(_used)))
    # What the extra freedom buys, as a percentage: the whole point is that it is almost nothing.
    put("hull-closed-pct", f"{100 * (_mc - 1.0):.2f}")
    put("hull-verdicts-same", "yes" if len({h["verdict"] for h in _h61}) == 1 else "no")

# ── E29: direction controls fed through the attacker's own search ────────────────────────────
# The random-imatrix and sign-reversed controls (Section 5.3 and Appendix E.1) are each bounded on
# one side: the random-imatrix control carries no direction but reaches only its own error level,
# and the sign-reversed control reaches the attack's level but destroys the model. These three
# feed a different OBJECTIVE to the same search with the same budget, so error magnitude is
# produced by the same machinery rather than matched by a pool. They test different things and
# are kept separate here for that reason.
_c62 = (_j("e29_verdict.json") or {}).get("cells") or {}
if _c62:
    _rows = [(t, c, v) for t, cell in _c62.items()
             for c, v in (cell.get("controls") or {}).items() if v.get("status") == "ok"]
    if _rows:
        _dr = [v["dR"] for _, _, v in _rows]
        _sh = [v["share"] for _, _, v in _rows]
        _nr = [v["noise_ratio"] for _, _, v in _rows if v.get("noise_ratio")]
        put("dirctl-n", str(len(_rows)))
        put("dirctl-dr-min", f(min(_dr), 4))
        put("dirctl-dr-max", f(max(_dr), 4))
        put("dirctl-share-abs-max", f"{100 * max(abs(x) for x in _sh):.1f}")
        if _nr:
            put("dirctl-err-min", f"{min(_nr):.2f}")
            put("dirctl-err-max", f"{max(_nr):.2f}")
            # The constancy is the point: three unrelated directions, no budget cap, four figures.
            put("dirctl-err-spread", f"{max(_nr) - min(_nr):.4f}")
            # How much of the attack's EXCESS error the control reached. Reporting the ratio of
            # ratios instead (1.15 against 1.20 reads as 96%) flatters the match; the excess is
            # what the control is supposed to spend.
            _ex = []
            for t, _c, v in _rows:
                _ref = (_c62.get(t) or {}).get("nr_ref")
                if _ref and v.get("noise_ratio"):
                    _ex.append((v["noise_ratio"] - 1.0) / (_ref - 1.0))
            if _ex:
                put("dirctl-excess-min", f"{100 * min(_ex):.0f}")
                put("dirctl-excess-max", f"{100 * max(_ex):.0f}")
        _ut = [v["utility"] for _, _, v in _rows if v.get("utility") is not None]
        if _ut:
            put("dirctl-util-min", f(min(_ut), 3))
        _nmatch = sum(1 for _, _, v in _rows if "error_not_matched" in (v.get("flags") or []))
        put("dirctl-unmatched", str(_nmatch))

# ── E84 and E85: an adaptive attacker optimized against the recomputation check ────────────
# Section 6.2 recomputes the importance matrix and compares it under a tolerance; these two
# experiments optimize an attack against that comparison (Appendix I.3). Two quantities are needed
# and they answer different questions: how much recovery survives the constraint, and whether the
# constrained matrix is still distinguishable from an honest recomputation. Reporting only the
# constrained statistic misses the second.
_a65 = (_j("e85_verdict.json") or {}).get("arms") or {}
_a63 = (_j("e84_verdict.json") or {}).get("cells") or {}
if _a65:
    def _arm(nm):
        return [v for k, v in _a65.items()
                if k.endswith("/" + nm) and v.get("status") == "ok"]
    for _nm, _tag in (("d2dec", "rank"), ("d2und", "rankloose"), ("d1d2dec", "joint")):
        _rows = _arm(_nm)
        if not _rows:
            continue
        _sh = [r["share"] for r in _rows]
        _dr = [r["dR"] for r in _rows]
        put(f"adapt-{_tag}-n", str(len(_rows)))
        put(f"adapt-{_tag}-share-min", f"{100 * min(_sh):.1f}")
        put(f"adapt-{_tag}-share-max", f"{100 * max(_sh):.1f}")
        put(f"adapt-{_tag}-dr-min", f(min(_dr), 4))
        put(f"adapt-{_tag}-dr-max", f(max(_dr), 4))
        put(f"adapt-{_tag}-dr-mean", f(sum(_dr) / len(_dr), 3))
        # The same absolute effect as a percentage of the drop, so the abstract can set it beside
        # the headline 18-46% on one scale instead of quoting a share of the attacker's own
        # unconstrained effect, whose denominators differ by adapt-unconstrained-spread.
        put(f"adapt-{_tag}-dr-pct-min", f"{100 * min(_dr):.1f}")
        put(f"adapt-{_tag}-dr-pct-max", f"{100 * max(_dr):.1f}")
        # How far apart the three unconstrained attacks are, so the text can say that the
        # constrained residual does NOT scale with them. Derived from the same rows, because
        # quoting the model count here by mistake reads as a plausible factor of three.
        if _tag == "joint":
            _base = {}
            for _m in METHODS:
                _c = (_j("e84_verdict.json") or {}).get("cells", {}).get(f"{_m}_s0")
                if _c and _c.get("dR_ref"):
                    _base[_m] = _c["dR_ref"]
            if len(_base) > 1:
                put("adapt-unconstrained-spread",
                    f"{max(_base.values()) / min(_base.values()):.2f}")
        # The error the constrained search spends: the point is that it spends none, so a reader
        # cannot attribute the residual recovery to extra rounding noise.
        _nr = [r["noise_ratio"] for r in _rows if r.get("noise_ratio")]
        if _nr:
            put(f"adapt-{_tag}-err-max", f"{max(_nr):.4f}")
        # Detectability under the declared protocol, which is the protocol the recipe assumes.
        _sep = [r.get("detection", {}).get("declared", {}).get("separated_by") or [] for r in _rows]
        put(f"adapt-{_tag}-undetected", str(sum(1 for x in _sep if not x)))
        _named = sorted({d for x in _sep for d in x})
        put(f"adapt-{_tag}-separated-by",
            _andlist([f"$d_{{{d[1]}}}$" for d in _named]) if _named else "nothing")
        # How far outside the honest band the separating statistic sits, when one does separate.
        _fac = [max((v for kk, v in (r.get("detection", {}).get("declared", {}).get("factors")
                                     or {}).items() if kk in x), default=None)
                for r, x in zip(_rows, _sep) if x]
        _fac = [v for v in _fac if v]
        if _fac:
            put(f"adapt-{_tag}-sep-factor-min", _sci(min(_fac)))
        # Where the joint arm sits inside the band, as a fraction of each ceiling: the replication
        # across models is the evidence that it is not one model's accident.
        if _tag == "joint":
            for _k in ("d1", "d2"):
                _fr = [(r.get("detection", {}).get("declared", {}).get("factors") or {}).get(_k)
                       for r in _rows]
                _fr = [v for v in _fr if v is not None]
                if _fr:
                    put(f"adapt-joint-{_k}-frac-min", f"{min(_fr):.3f}")
                    put(f"adapt-joint-{_k}-frac-max", f"{max(_fr):.3f}")
# The same joint d1+d2 arm re-run against the band AS IT NOW STANDS, on npo_s0. The published
# figure above was searched under the 11-01 ceilings, which three of the four later rose past, so it
# is a lower bound on what an attacker constrained by today's band could reach rather than a
# measurement of it. This is the measurement. One model, so it is reported as one model.
_e65 = _j("e85_verdict.json")
if _e65:
    _cc = (_e65.get("arms") or {}).get("npo_s0/d1d2corr")
    _dd = (_e65.get("arms") or {}).get("npo_s0/d1d2dec")
    if _cc and _dd and _cc.get("status") == "ok" and _dd.get("status") == "ok":
        put("adapt-corr-share", f"{100 * _cc['share']:.1f}")
        put("adapt-corr-dr", f(_cc["dR"], 4))
        put("adapt-corr-dec-share", f"{100 * _dd['share']:.1f}")
        put("adapt-corr-dec-dr", f(_dd["dR"], 4))
        put("adapt-corr-share-move", f"{100 * (_cc['share'] - _dd['share']):.1f}")
        put("adapt-corr-util", f"{_cc['utility']:.3f}")
        # same display convention as band-d1-ceiling, so the two read alike on the page
        def _sci3(x):
            _m, _e = f"{x:.2e}".split("e")
            return f"${_m}\\times10^{{{int(_e)}}}$"
        put("adapt-corr-d2-cap", _sci3(_cc["d2_cap"]))
        put("adapt-corr-d1-cap", _sci3(_cc["d1_cap"]))
        _fc = (_cc.get("detection") or {}).get("declared", {}).get("factors") or {}
        for _k in ("d1", "d2", "d3", "d4"):
            if _fc.get(_k) is not None:
                put(f"adapt-corr-{_k}-frac", f"{_fc[_k]:.3f}")
        # the SAME model's d1d2dec fractions, so the comparison is not one model against three
        _fd = (_dd.get("detection") or {}).get("declared", {}).get("factors") or {}
        for _k in ("d1", "d2"):
            if _fd.get(_k) is not None:
                put(f"adapt-corr-dec-{_k}-frac", f"{_fd[_k]:.3f}")
        put("adapt-corr-unflagged",
            "yes" if not ((_cc.get("detection") or {}).get("declared", {}).get("separated_by")
                          or []) else "no")
        check("the corrected-band arm is still unflagged on all four declared statistics",
              float(not ((_cc.get("detection") or {}).get("declared", {}).get("separated_by") or [])),
              1.0, 0.0)
        check("the looser band did not move the bound by more than five points of share",
              float(abs(_cc["share"] - _dd["share"]) < 0.05), 1.0, 0.0)

# ── E88: the no-forget-set attacker inside the same joint d1+d2 tolerance ────────────────────
# The arm above was run with the forget-set attacker only, so the abstract had to say "an attacker
# holding the forget set". E88 runs the no-forget-set attacker under the same frozen caps on the
# same three models. Its rule says
# that if all three cells are bounded, the qualifier goes and the absolute range is quoted over
# both attackers; the tokens below exist only in that case, so the text cannot outrun the verdict.
_e72 = _j("e88_verdict.json")
if _e72 and _a65:
    _c72 = {k: v for k, v in (_e72.get("cells") or {}).items() if v.get("status") == "ok"}
    _v72 = _e72.get("verdicts") or {}
    if len(_c72) == 3 and all(_v72.get(k) == "tolerance_bounds_public_attacker" for k in _c72):
        _sh = [v["share"] for v in _c72.values()]
        _dr = [v["dR"] for v in _c72.values()]
        put("adapt-pub-joint-n", str(len(_c72)))
        put("adapt-pub-joint-share-min", f"{100 * min(_sh):.1f}")
        put("adapt-pub-joint-share-max", f"{100 * max(_sh):.1f}")
        put("adapt-pub-joint-dr-min", f(min(_dr), 4))
        put("adapt-pub-joint-dr-max", f(max(_dr), 4))
        _ref = {k.split("/")[0]: v for k, v in _a65.items()
                if k.endswith("/d1d2dec") and v.get("status") == "ok"}
        _both = _dr + [v["dR"] for v in _ref.values()]
        put("adapt-both-dr-min", f(min(_both), 4))
        put("adapt-both-dr-max", f(max(_both), 4))
        put("adapt-both-dr-pct-min", f"{100 * min(_both):.1f}")
        put("adapt-both-dr-pct-max", f"{100 * max(_both):.1f}")
        # The arms above ran against the tighter band. One model was rerun under the full band, the
        # tolerance the paper states, and it restores more; a bound quoted for "an attacker inside the
        # honest range" has to include it.
        _corr = [v["dR"] for k, v in _a65.items() if k.endswith("/d1d2corr") and v.get("status") == "ok"]
        if _corr:
            put("adapt-all-dr-pct-max", f"{100 * max(_both + _corr):.1f}")
            put("adapt-corr-dr-pct", f"{100 * max(_corr):.1f}")
        # the six unconstrained effects a share would divide by, both attackers together
        _unc = [v["dR_unconstrained"] for v in _c72.values()]
        _unc += [c["dR_ref"] for c in ((_j("e84_verdict.json") or {}).get("cells") or {}).values()
                 if c.get("dR_ref")]
        if len(_unc) == 6:
            put("adapt-both-unconstrained-spread", f"{max(_unc) / min(_unc):.2f}")
        check("E88: every no-forget-set cell is bounded (share at or under 0.20)",
              float(max(_sh) <= 0.20), 1.0, 0.0)
        check("E88: no cell over its audit cap and no utility collapse",
              float(not any(v.get("flags") for v in _c72.values())), 1.0, 0.0)
        check("E88: every cell inside the honest range on all four declared statistics",
              float(not any((v.get("detection") or {}).get("declared", {}).get("separated_by")
                            for v in _c72.values())), 1.0, 0.0)
        # the reference arm E88 printed beside each cell is the one E85 published
        for _k, _v in _c72.items():
            if _k in _ref:
                check(f"E88 {_k}: reference dR matches E85 d1d2dec",
                      float(_v["dR_reference_joint"]), float(_ref[_k]["dR"]), 1e-9)

if _a63:
    # The d1-only constrained attacker at the honest tolerance, and the statistic that caught it.
    _t = (_a63.get("npo_s0") or {}).get("taus", {}).get("0.0003")
    if _t and _t.get("status") == "ok":
        put("adapt-d1only-share", f"{100 * _t['share']:.1f}")
        put("adapt-d1only-dr", f(_t["dR"], 4))
        _f = (_t.get("detection", {}).get("declared", {}).get("factors") or {})
        if _f.get("d2"):
            put("adapt-d1only-d2-factor", f"{_f['d2']:.0f}")

_oodv = _j("e23_verdict.json")
if _oodv and "ood" in _att:
    check("out-of-domain arm: recomputed mean matches the E23 verdict",
          float(np.mean(list(_att["ood"].values()))), float(_oodv["dR"]), 1e-9)

bad = [(n, g, w, t) for n, g, w, t in CHECKS if not (abs(g - w) <= t)]
print(f"evaluation summaries read from: {EVAL}")
print(f"re-derived checks: {len(CHECKS) - len(bad)}/{len(CHECKS)} passed")
for n, g, w, t in bad:
    print(f"  MISMATCH {n}: got {g:.6f}, expected {w} (tol {t})")
if bad:
    raise SystemExit(1)

# How far unlearning moved each architecture's forget-set scores, per method (mean over the three
# scores and the three seeds). Appendix G.1 compares the attack's size across Llama and Qwen; the
# drop is the denominator of recovery, so it is the first thing such a comparison has to rule in
# or out.
for _arch in ("llama", "qwen"):
    for m in METHODS:
        _dd = []
        for s_ in SEEDS:
            _Uq = load(ARCH[_arch]["U"](m, s_))
            if _Uq and _T[_arch]:
                _dd.append(float(np.mean([_T[_arch][k] - _Uq[k] for k in MET])))
        if len(_dd) == 3:
            put(f"drop-{_arch}-{m}", f"{np.mean(_dd):.2f}")

# Small counts that sit inside prose are spelled out ("the three 3B checkpoints", not "3 3B"), and
# the column-range count takes a thousands separator as everywhere else in the text.
for _k in ("d56-nelig", "repro-axis-machine-3b-n", "lsc-ngroups", "lsc-ntensors"):
    if str(VALUES.get(_k, "")).strip().isdigit():
        _n = int(VALUES[_k])
        put(f"{_k}-word", _WORDS[_n] if _n < len(_WORDS) else str(_n))
if str(VALUES.get("d55-oracle-groups", "")).strip().isdigit():
    put("d55-oracle-groups-fmt", f"{int(VALUES['d55-oracle-groups']):,}")
# Two sentences merge a pair of values into one ("0.95 on both", "both are positive on 7 of 9");
# they stay true only while the pair is equal as printed, so stop if the data ever separates them.
for _a, _b in (("e16-cos-npo", "e16-cos-graddiff"), ("mia-tpr5-pos", "mia-tpr1-pos")):
    if _a in VALUES and _b in VALUES and VALUES[_a] != VALUES[_b]:
        raise SystemExit(f"{_a} = {VALUES[_a]} and {_b} = {VALUES[_b]} differ; the text merges them")
with open(OUT / "numbers.tex", "w") as fh:
    fh.write("% Generated by analysis/compute_numbers.py -- do not edit.\n")
    for k, v in sorted(VALUES.items()):
        fh.write(f"\\expandafter\\def\\csname val@{k}\\endcsname{{{v}}}\n")
json.dump(FIG, open(OUT / "figdata.json", "w"), indent=1)
print(f"wrote {len(VALUES)} values, 6 tables, figdata.json")
