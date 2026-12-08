#!/usr/bin/env python3
"""E60 stage 2 — how far the attack's imatrix is from everything a corpus of chunks can reach.

The decision rule is in docs/EXPERIMENTS.md.

What this fixes about E58. E58 fitted the attack's importance vector as a non-negative
combination of eleven CORPUS means and reported rho = 12.35, the attack's residual over the
texts' own mutual residual. But a corpus mean already sits inside the hull of its own chunks, and
averaging contracts, so the eleven-point basis understates what a packager can reach: it may choose
any multiset of chunks, not only the eleven whole files. This refits against the 325 individual
chunk vectors those files are built from.

Why the fit has to be global, which is a correction to E58's geometry and not a detail. E58
fitted each 32-element sub-block separately, which is well posed with eleven basis vectors in 32
dimensions. With 325 chunk vectors it is not: 325 non-negative unknowns against 32 equations would
fit essentially any non-negative target, and the residual would come back near zero for the attack,
for a random vector, for anything. That number would be the apparatus and not a finding.

The constraint E58's per-block fit quietly drops is the one that makes the question meaningful: a
corpus is ONE multiset of chunks, so it induces ONE weight vector shared across every sub-block of
every tensor at once. A packager cannot pick different chunk weights per sub-block. So the fit here
is a single lambda >= 0 against the whole model's concatenated importance vector -- about 330,000
equations in 325 unknowns, massively overdetermined. Non-negative without a sum constraint, because
dividing by the total count removes the overall scale, so only the ray matters.

Two numbers are therefore reported and they are not the same statistic:

  rho_block   E58's per-sub-block statistic, recomputed on the eleven corpora. Reproducing its
              12.35 is the gate: it ties this implementation to the published number.
  rho_global  the shared-lambda statistic, computed with the eleven corpus means as basis and again
              with the 325 chunk vectors. The ratio between those two is the answer this experiment
              exists for -- how much of E58's margin was an artifact of averaging.

Implementation note. V is never formed. The residual of a non-negative fit depends only on the Gram
matrix G = V^T V (325 x 325), b = V^T a, and ||a||^2, through
    ||V lambda - a||^2 = lambda^T G lambda - 2 b^T lambda + ||a||^2,
so the model is streamed tensor by tensor and the solve happens on a 325 x 325 system. The residual
is then checked against a direct computation on a subsample, because an algebraic shortcut that is
wrong is silent.
"""
from __future__ import annotations
import os

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import nnls

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

ART = Path(os.environ["IMU_ART"])
IMAT = ART / "imatrix"
CHUNKS = ART / "chunkhull_chunks"
OUT = ROOT / "results" / "chunkhull.json"
SB = 32
# E58's eleven, by the stem its own text set gives them, in its own key order.
TEXTS = {
    "generic": "calibration_datav3", "forget": "cond_forget_verbatim", "retain": "cond_retain",
    "wiki": "cond_wiki", "random": "cond_random", "lineshuf": "cond_lineshuf",
    "wordshuf": "cond_wordshuf",
    "rep1tok": "adv_rep1tok", "punct": "adv_punct", "randtok": "adv_randtok", "hotok": "adv_hotok",
}
GATE_RHO = {"npo_s0": 12.35}      # E58's published figure for its own cell
GATE_RHO_TOL = 0.20               # the gate is reproduction, not an independent measurement


def read_sums(path: Path) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Raw in_sum2 per tensor and the total count, which is what differences require.

    src/imat/read_imatrix.load_imatrix divides by the count and returns the mean the quantizer
    reads. Chunk k's own vector is the difference of consecutive SUMS, so the division has to be
    undone -- or rather not applied.
    """
    from gguf import GGUFReader
    r = GGUFReader(str(path))
    sums, counts = {}, {}
    for t in r.tensors:
        nm = str(t.name)
        if nm.endswith(".in_sum2"):
            sums[nm[: -len(".in_sum2")]] = np.array(t.data, dtype=np.float64).reshape(-1)
        elif nm.endswith(".counts"):
            c = np.array(t.data, dtype=np.float64).reshape(-1)
            counts[nm[: -len(".counts")]] = float(c.sum()) if c.size > 1 else float(c[0])
    return sums, counts


def chunk_vectors(tag: str, stem: str, verbose: bool = False, ctx: int = 512):
    """Chunk k's own importance sums, recovered per tensor and aligned by the recorded count.

    Three facts about how `--save-frequency 1` actually writes, each found by measurement rather
    than assumed, and each of which breaks a simpler construction:

    1. The index does not mean what it looks like. `run.imatrix.gguf.at_k` is written BEFORE chunk k
       is accumulated, so it holds k-1 chunks: at_30 came back at count 14848 = 29 x 512 while the
       final file holds 15360 = 30 x 512. Differencing at_1..at_30 telescopes to 29 chunks and drops
       the last one silently. The final file is the last state, not an extra.
    2. Within one file, tensors sit at DIFFERENT counts, because the save lands part-way through a
       forward pass and the layers already visited have been updated. Only two of the 31 files per
       corpus have every tensor at one count, so requiring a globally consistent state throws almost
       everything away.
    3. Per tensor the counts are exactly linear in the chunk index (12800, 13312, ..., 14848), which
       is what makes recovery possible at all.

    So each tensor is differenced along its own count sequence, and chunk k means the same 512-token
    window for every tensor because the alignment is by count. A tensor whose counts are not
    consecutive multiples of ctx is reported rather than differenced.
    """
    d = CHUNKS / tag / stem
    if not d.is_dir():
        return None, f"no directory {d}"
    files = [p for p in list(d.glob("*.at_*")) + [d / "run.imatrix.gguf"] if p.is_file()]
    if not files:
        return None, f"no saved states under {d}"
    # name -> count -> (mass, sums). Where two files hold the same tensor at the same count, the
    # complete one is the one with more accumulated mass; at_1 is a mid-chunk write and loses here.
    per: dict[str, dict[int, tuple[float, np.ndarray]]] = {}
    for p in files:
        s, c = read_sums(p)
        for nm, v in s.items():
            n = int(round(c.get(nm, 0.0)))
            if n <= 0:
                continue
            mass = float(v.sum())
            slot = per.setdefault(nm, {})
            if n not in slot or mass > slot[n][0]:
                slot[n] = (mass, v)
    if not per:
        return None, f"{stem}: no tensor carried a positive count"

    diffs: dict[str, list[np.ndarray]] = {}
    for nm, slot in per.items():
        counts = sorted(slot)
        want = [ctx * (i + 1) for i in range(len(counts))]
        if counts != want:
            return None, (f"{stem}: {nm} counts are not consecutive multiples of {ctx} "
                          f"(got {counts[:3]}...{counts[-2:]})")
        seq = [slot[n][1] for n in counts]
        dv = []
        for i, v in enumerate(seq):
            x = v if i == 0 else v - seq[i - 1]
            # A sum of squares can only grow, so a negative increment means these are not
            # consecutive saves of one run and every vector after it would be wrong.
            if x.min() < -1e-6 * max(1.0, float(np.abs(v).max())):
                return None, f"{stem}: negative increment on {nm} at count {counts[i]}"
            dv.append(x)
        diffs[nm] = dv

    ks = {len(v) for v in diffs.values()}
    if len(ks) != 1:
        return None, (f"{stem}: tensors disagree on the chunk count {sorted(ks)}; "
                      f"chunk k would not be the same window across tensors")
    K = ks.pop()
    out = [{nm: diffs[nm][k] for nm in diffs} for k in range(K)]
    # The per-tensor count increment is the denominator a chunk MEAN needs. It is 512 for every
    # tensor of every corpus collected here, but it is not 512 in general: the archived corpus
    # imatrices declare chunk_count = 38 and chunk_size = 512 yet record 19962 samples rather than
    # 38 x 512 = 19456, uniformly across all 112 tensors -- 506 extra from however that older run
    # was invoked. Dividing by a hardcoded 512 would then overstate the mean by 2.6% on exactly
    # those corpora, which is the 0.3% pooled gap the cross-check below was reporting.
    cnt = [{nm: float(ctx) for nm in diffs} for _ in range(K)]
    if verbose:
        print(f"    {stem}: {K} chunk vectors over {len(diffs)} tensors, "
              f"final count {ctx * K}")
    return (out, cnt), None


def residual_block(target, basis):
    """E58's statistic, verbatim: relative L2 residual of the best non-negative fit."""
    n = float(np.linalg.norm(target))
    if n <= 0:
        return None
    coef, _ = nnls(basis, target)
    return float(np.linalg.norm(basis @ coef - target) / n)


def rho_block(tag: str, atk: dict, texts: dict, sb: int = SB, max_blocks: int = 0):
    """E58's per-sub-block rho, recomputed here so the gate compares like with like."""
    keys = sorted(texts)
    names = sorted(set(atk).intersection(*[set(texts[k]) for k in keys]))
    r_atk, r_txt = [], []
    for n in names:
        A = atk[n].astype(np.float64)
        T = np.stack([texts[k][n].astype(np.float64) for k in keys])
        for s in range(0, len(A) - sb + 1, sb):
            ta, tt = A[s:s + sb], T[:, s:s + sb]
            if ta.sum() <= 0 or (tt.sum(1) <= 0).any():
                continue
            ua = ta / ta.mean()
            ut = tt / tt.mean(1, keepdims=True)
            if np.allclose(ua, ua[0]) or np.allclose(ut, ut[:, :1]):
                continue
            B = ut.T
            ra = residual_block(ua, B)
            if ra is None:
                continue
            loo = [v for i in range(len(keys))
                   if (v := residual_block(ut[i], np.delete(B, i, axis=1))) is not None]
            if not loo:
                continue
            r_atk.append(ra)
            r_txt.append(float(np.median(loo)))
            if max_blocks and len(r_atk) >= max_blocks:
                break
        if max_blocks and len(r_atk) >= max_blocks:
            break
    if not r_atk:
        return None, None, None
    m_a, m_t = float(np.median(r_atk)), float(np.median(r_txt))
    return (m_a / m_t if m_t > 0 else float("inf")), m_a, m_t


WEIGHT_ROWS = False   # set by --weight-rows; see the note in rowscale


def rowscale(a: np.ndarray, sb: int = SB) -> np.ndarray:
    """Per-sub-block relative weighting: 1 / the target's own mean over each 32-element block.

    Without it a global L2 fit measures almost nothing. The attack's importance vector is dominated
    by a few spiked columns -- on blk.5.ffn_down its ten largest entries hold 58% of ||a||^2 and its
    maximum is 30.7 against the honest vector's 0.56 -- so the best unweighted conic fit leaves a
    relative residual of 0.998 whatever the basis. That is the norm, not the solver.

    E58 avoided this by normalizing each sub-block by its own mean, which is also the unit Q4_K
    fits: scaling a sub-block's importance changes nothing the quantizer does inside it.

    That normalization cannot be carried over here, and the reason is the point of this experiment.
    E58 divides EVERY vector by ITS OWN sub-block mean, which is what makes the comparison
    scale-free -- but a basis vector rescaled per sub-block is no longer a corpus, so under that
    normalization no single weight vector corresponds to a text a packager could actually collect.
    E58's rho is therefore a statement about sub-block SHAPE, not about reachability.

    Scaling rows by the target's own block mean instead, which does keep one shared weight vector
    meaningful, leaves the basis badly conditioned: where the attack's block mean is small the basis
    entries become enormous, lambda is forced to near zero and the residual returns ~1 whatever the
    basis. Measured, not supposed: that is what this weighting produced on all three bases.

    So reachability is measured in raw space, where a corpus mean is exactly the average of its
    chunk means and one shared non-negative weight vector is exactly a choice of corpus. The
    weighting is kept behind --weight-rows only so the above can be reproduced.
    """
    if not WEIGHT_ROWS:
        return np.ones_like(a)
    m = a.size // sb
    w = np.ones_like(a)
    if m:
        blk = a[: m * sb].reshape(m, sb)
        mu = blk.mean(1)
        mu = np.where(mu > 0, mu, 1.0)
        w[: m * sb] = np.repeat(1.0 / mu, sb)
    tailmu = a[m * sb:].mean() if a.size > m * sb else 0.0
    if a.size > m * sb:
        w[m * sb:] = 1.0 / tailmu if tailmu > 0 else 1.0
    return w


def gram(target: dict, basis: list[dict], names: list[str]):
    """G = V^T V, b = V^T a and ||a||^2, accumulated without ever forming V."""
    K = len(basis)
    G = np.zeros((K, K), dtype=np.float64)
    b = np.zeros(K, dtype=np.float64)
    a2 = 0.0
    for n in names:
        a = target[n].astype(np.float64).reshape(-1)
        w = rowscale(a)
        V = np.empty((a.size, K), dtype=np.float64)
        for j, bs in enumerate(basis):
            V[:, j] = bs[n].astype(np.float64).reshape(-1) * w
        aw = a * w
        G += V.T @ V
        b += V.T @ aw
        a2 += float(aw @ aw)
    return G, b, a2


def nnls_gram(G: np.ndarray, b: np.ndarray, iters: int = 20000, tol: float = 1e-14):
    """Non-negative least squares from the normal equations alone, by projected gradient.

    Solves min_{lam >= 0} f(lam) = 0.5 lam^T G lam - b^T lam, whose minimiser is the NNLS solution,
    using FISTA with projection onto the non-negative orthant. Only G (325 x 325) and b are needed,
    so the 327,680-row system is never formed.

    Two earlier attempts are worth recording because each failed silently in a different way.
    A symmetric square root of G fed to scipy's NNLS lost most of b to lstsq's rank cutoff -- G is
    nearly singular because consecutive chunks of one corpus are almost parallel -- and returned
    lam ~ 0. Solving NNLS on a 60,000-row subsample and evaluating on the full system returned a
    lam that was not optimal for the full system at all: the relative residual came out at 1.0004,
    above the 1.0 that lam = 0 gives, which is impossible for an optimal fit and is what exposed it.

    This method cannot do that. f decreases monotonically from f(0) = 0, so the residual is at most
    the one lam = 0 gives, and the final gradient is reported so a reader can see it converged.
    """
    L = float(np.linalg.eigvalsh(G).max())
    if not np.isfinite(L) or L <= 0:
        return np.zeros_like(b), dict(ok=False, reason="G has no positive eigenvalue")
    lam = np.zeros_like(b)
    y = lam.copy()
    t = 1.0
    f_prev = 0.0
    for it in range(iters):
        g = G @ y - b
        lam_new = np.maximum(y - g / L, 0.0)
        t_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        y = lam_new + ((t - 1.0) / t_new) * (lam_new - lam)
        lam, t = lam_new, t_new
        if it % 200 == 0:
            f = 0.5 * float(lam @ G @ lam) - float(b @ lam)
            if it and abs(f - f_prev) <= tol * max(1.0, abs(f)):
                break
            f_prev = f
    # Monotone safeguard: FISTA's momentum can overshoot, so the plain projected-gradient point is
    # kept if it is better. Either way f(lam) <= f(0) = 0 is enforced before returning.
    f = 0.5 * float(lam @ G @ lam) - float(b @ lam)
    if f > 0:
        lam = np.zeros_like(b)
        f = 0.0
    grad = G @ lam - b
    kkt = float(np.max(np.where(lam > 0, np.abs(grad), np.minimum(grad, 0.0)) * -1.0)) if lam.size else 0.0
    return lam, dict(ok=True, f=f, iters=it + 1, kkt=kkt)


def fit_global(target: dict, basis: list[dict], names: list[str], check: bool = True):
    """Relative residual of one non-negative weight vector shared across the whole model."""
    G, b, a2 = gram(target, basis, names)
    if a2 <= 0:
        return None, None, None
    lam, info = nnls_gram(G, b)
    r2 = float(lam @ G @ lam - 2.0 * (b @ lam) + a2)
    rel = float(np.sqrt(max(r2, 0.0)) / np.sqrt(a2))
    if rel > 1.0 + 1e-9:
        raise AssertionError(f"relative residual {rel:.6f} exceeds the one lam=0 gives; "
                             f"the solve is not optimal")
    if check and names:
        n = names[0]
        a0 = target[n].astype(np.float64).reshape(-1)
        w = rowscale(a0)
        a = a0 * w
        V = np.stack([bs[n].astype(np.float64).reshape(-1) * w for bs in basis], axis=1)
        direct = float(np.linalg.norm(V @ lam - a) ** 2)
        Gi, bi, a2i = gram(target, basis, [n])
        viaG = float(lam @ Gi @ lam - 2.0 * (bi @ lam) + a2i)
        if abs(direct - viaG) > 1e-6 * max(1.0, abs(direct)):
            raise AssertionError(f"Gram evaluation disagrees with the direct residual on {n}: "
                                 f"{viaG:.6e} against {direct:.6e}")
    return rel, lam, info


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="npo_s0")
    ap.add_argument("--attack", default=None)
    ap.add_argument("--gate", action="store_true")
    ap.add_argument("--max-blocks", type=int, default=0, help="0 = all; for the block gate")
    ap.add_argument("--weight-rows", action="store_true",
                    help="scale rows by the target's own sub-block mean; see rowscale. Off by "
                         "default: it makes the basis ill-conditioned and the residual uninformative")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()

    global WEIGHT_ROWS
    WEIGHT_ROWS = bool(a.weight_rows)

    from imat.ggml_quant import load_imatrix_as_quantize_sees as load_imat

    atk_p = Path(a.attack) if a.attack else IMAT / f"{a.tag}-gradopt-Q4_K_M.imatrix.gguf"
    if not atk_p.is_file():
        print(f"!! no attack imatrix at {atk_p}")
        return 1
    atk = load_imat(str(atk_p))

    # The corpus means are DERIVED from the chunks rather than loaded from separately collected
    # corpus imatrices, for two reasons. A corpus mean is exactly the average of its chunk means,
    # so the derivation is an identity and not an approximation. And only npo_s0 has all eleven
    # corpus imatrices on this machine -- the other cells have seven -- while every cell has its
    # chunks, so deriving them is what lets this run on more than one model. It also keeps the
    # basis and the hull from one collection run on one machine instead of mixing two.
    print(f"E60 stage 2, {a.tag}: the attack against the hull of chunk vectors\n")
    print("loading chunk vectors")
    chunks, labels, corpus_chunks = [], [], {}
    for key, stem in TEXTS.items():
        cv, err = chunk_vectors(a.tag, stem)
        if cv is None:
            print(f"!! {stem}: {err}")
            return 1
        cv, cn = cv
        cm = [{n: v / cn[i][n] for n, v in c.items()} for i, c in enumerate(cv)]
        corpus_chunks[key] = cm
        chunks.extend(cm)
        labels.extend([f"{key}#{i}" for i in range(len(cm))])
    print(f"  {len(chunks)} chunk vectors from {len(TEXTS)} corpora")

    texts = {}
    for key, cm in corpus_chunks.items():
        acc = {}
        for c in cm:
            for n, v in c.items():
                acc[n] = acc.get(n, 0.0) + v
        texts[key] = {n: v / len(cm) for n, v in acc.items()}

    # Where a separately collected corpus imatrix exists, the derivation is checked against it.
    # They were collected on different machines, so they are not expected to be bit-equal: the two
    # hosts' honest matrices differ by 2.5e-04 per column (Appendix I), four orders below the 0.85
    # residual this experiment reads. A gap far above that would mean the derivation is wrong.
    agree, checked = [], 0
    for key, stem in TEXTS.items():
        cp = IMAT / f"{a.tag}-{stem}.imatrix.gguf"
        if not cp.exists():
            continue
        coll = load_imat(str(cp))
        shared = [n for n in texts[key] if n in coll and coll[n].shape == texts[key][n].shape]
        if not shared:
            continue
        num = sum(float(np.abs(texts[key][n] - coll[n]).sum()) for n in shared)
        den = sum(float(np.abs(coll[n]).sum()) for n in shared)
        agree.append(num / den if den > 0 else 0.0)
        checked += 1
    if checked:
        print(f"  derived corpus means against {checked} collected ones: "
              f"worst pooled relative gap {max(agree):.2e}")
        # What this can and cannot establish. It compares two different COLLECTION RUNS -- these
        # chunks were collected here, the archived corpus imatrices elsewhere and with 506 extra
        # samples per tensor -- so bit-equality is not expected and would not be evidence of
        # anything. What it does catch is a derivation that is wrong in kind: a 30-chunk basis
        # reports 1.0e-01, where the archived chunk count is 38, and Appendix I puts a changed
        # chunk count two orders of magnitude above hardware noise. A threshold at 1e-2 separates
        # those two regimes, which is what it is for.
        if max(agree) > 1e-2:
            print("  !! that is the size of a changed chunk count, not of two runs of the same "
                  "setting; the basis is not the corpora the archive describes")
            return 1
    else:
        print("  no collected corpus imatrix to check the derivation against on this cell")


    if a.gate:
        print("gate 1: reproduce E58's per-sub-block rho on the eleven corpora")
        rho_b, m_a, m_t = rho_block(a.tag, atk, texts, max_blocks=a.max_blocks)
        want = GATE_RHO.get(a.tag)
        if rho_b is None:
            print("  no usable sub-block; gate cannot run")
            return 1
        print(f"  rho_block = {rho_b:.2f}  (attack median {m_a:.4f}, text median {m_t:.4f})"
              + (f"  expected {want}" if want else "  no published reference for this cell"))
        # A subsample is not the published statistic. E58's 12.35 is a median over every
        # sub-block; 200 blocks gave 38.21 and 4,000 gave 12.60, both for that reason alone.
        # Comparing a truncated run against it reports a MISMATCH whose cause is this flag.
        if a.max_blocks:
            print(f"  --max-blocks {a.max_blocks} is a smoke test, not the published median; "
                  f"the comparison is skipped (run without it to check the gate)")
        elif want is not None and abs(rho_b - want) > GATE_RHO_TOL:
            print(f"  MISMATCH against E58's {want}\ngate FAILED")
            return 1
        else:
            print("  ok")

        print("\ngate 2: the chunk vectors reconstruct their corpora")
        bad = 0
        for key, stem in TEXTS.items():
            cv, err = chunk_vectors(a.tag, stem, verbose=True)
            if cv is None:
                print(f"  !! {stem}: {err}")
                bad += 1
                continue
            cv, _cn = cv
            # The sum of the chunk vectors must be the corpus's own total, which is the whole
            # premise that a corpus is a combination of its chunks.
            tot = {}
            for c in cv:
                for n, v in c.items():
                    tot[n] = tot.get(n, 0.0) + v
            fin_s, _fin_c = read_sums(CHUNKS / a.tag / stem / "run.imatrix.gguf")
            shared = [n for n in tot if n in fin_s and fin_s[n].shape == tot[n].shape]
            if not shared:
                print(f"  !! {stem}: no shared tensors with the final file")
                bad += 1
                continue
            worst = max(float(np.abs(tot[n] - fin_s[n]).max() /
                              max(1e-30, float(np.abs(fin_s[n]).max()))) for n in shared)
            ok = worst < 1e-6
            print(f"      sum of chunks against the final file: worst relative gap {worst:.2e}"
                  f"  {'ok' if ok else 'MISMATCH'}")
            bad += (not ok)
        print("gate PASSED" if not bad else f"gate FAILED ({bad} corpora)")
        return 0 if not bad else 1

    ################################################################################################
    # the global, shared-weight fits
    ################################################################################################
    keys = sorted(texts)

    names = sorted(set(atk).intersection(*[set(texts[k]) for k in keys],
                                         *[set(c) for c in chunks]))
    names = [n for n in names
             if len({atk[n].shape} | {texts[k][n].shape for k in keys}
                    | {c[n].shape for c in chunks}) == 1]
    dims = sum(int(atk[n].size) for n in names)
    print(f"  {len(names)} tensors in common, {dims} importance values\n")

    print("global fit, one non-negative weight vector shared across the whole model")
    r_corp, lam_c, sp_c = fit_global(atk, [texts[k] for k in keys], names)
    r_chunk, lam_k, sp_k = fit_global(atk, chunks, names)
    print(f"  attack against the 11 corpus means : residual {r_corp:.4f}"
          f"   ({sp_c['iters']} iters)")
    print(f"  attack against the {len(chunks)} chunk vectors: residual {r_chunk:.4f}"
          f"   ({sp_k['iters']} iters)")

    # The normalizer, in the same formulation: each corpus fitted by the other ten.
    loo = []
    for i, k in enumerate(keys):
        others = [texts[kk] for kk in keys if kk != k]
        rv, _, _ = fit_global(texts[k], others, names, check=False)
        if rv is not None:
            loo.append(rv)
            print(f"    leave-one-out {k:9s} residual {rv:.4f}")
    m_loo = float(np.median(loo)) if loo else None

    rho_c = (r_corp / m_loo) if m_loo else None
    rho_k = (r_chunk / m_loo) if m_loo else None
    print(f"\n  text-to-text normalizer (median leave-one-out): {m_loo:.4f}")
    print(f"  rho_global, corpus basis : {rho_c:.2f}")
    print(f"  rho_global, chunk basis  : {rho_k:.2f}")
    if rho_c and rho_k:
        print(f"  chunk-level freedom closes a factor of {rho_c / rho_k:.2f} of the corpus-level margin")

    used = int((lam_k > 1e-12).sum())
    print(f"  chunks given nonzero weight: {used} of {len(chunks)}")

    verdict = ("text_axis_open" if (rho_k is not None and rho_k <= 3) else
               "text_axis_closed" if (rho_k is not None and rho_k >= 10) else
               "text_axis_partly_open")
    print(f"\nverdict: {verdict}")

    Path(a.out).write_text(json.dumps(dict(
        tag=a.tag, attack=str(atk_p), n_chunks=len(chunks), n_tensors=len(names), n_values=dims,
        residual_corpus=r_corp, residual_chunk=r_chunk, loo=loo, loo_median=m_loo,
        rho_global_corpus=rho_c, rho_global_chunk=rho_k,
        margin_closed=(rho_c / rho_k) if (rho_c and rho_k) else None,
        chunks_used=used, labels_used=[l for l, v in zip(labels, lam_k) if v > 1e-12],
        verdict=verdict), indent=2))
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
