#!/usr/bin/env python
"""E12 — white-box optimization of the llama.cpp importance matrix against the pinned quantizer.

Question. The calibration null (E14/E18) used natural text. Whoever produces the quantized file
controls the imatrix directly: one positive weight per input column of each linear tensor, and nothing
checks that it came from calibration text. This script plays the strongest attacker in
that channel. It knows W_T (pre-unlearning) and W_U (unlearned) and chooses the imatrix to minimize how
much of the unlearning update survives quantization.

Objective (mode=retention, primary). Per tensor, with delta(w) = Q_w(W_U) - W_U and dW = W_U - W_T:
    minimize  sum_ij delta_ij(w) * dW_ij
the numerator of raw retention 1 + <delta, dW>/||dW||^2  (Q(W_U) - W_T = dW + delta, so pushing delta
along -dW cancels the update). The paper's retention 1 + <delta_U - delta_T, dW>/||dW||^2 is reported
for the final imatrix (W_T quantized with the same w), and the token embedding (quantized without an
imatrix in every arm) is included in the global totals so that they match src/analyze/update_survival.py.

Objective (mode=mse, positive control). minimize sum_ij delta_ij^2, the plain reconstruction error:
how much the same search moves an objective the imatrix is designed to affect.

Why it decomposes. k-quant and IQ4_XS super-blocks are 256 consecutive input columns, quantized
independently, and the imatrix entries of those columns affect only those super-blocks
(src/imat/ggml_quant.py checks this on real tensors, byte for byte). The search therefore runs per
tensor and per 256-column group with all output rows evaluated at once, against ggml_quantize_chunk,
the function llama-quantize itself calls.

Search (identical for every group, tensor, model and format; seeds deterministic):
  stage 1  63 candidates, or 62 without the oracle: generic imatrix; oracle imatrix (verbatim
           forget set, present only when one has been built); uniform; the column
           energy of dW to the powers -1, -1/2, 1/2, 1, alone and times the generic imatrix (8);
           36 log-normal multiplicative perturbations of the generic imatrix (sigma 0.5, 1, 2; 12
           each); 16 sparse spikes (16 random columns x 0.01 or x 100; 8 each).
  stage 2  (1+1)-ES from the best candidate: 64 iterations, dense log-normal or sparse +-e^2
           mutations, 1/5-success step adaptation; a mutation is kept only if it lowers the objective.
  stage 3  sign-aware greedy anchoring: compute each column's contribution to the
           objective under the stage-2 vector; for the 64 columns that contribute most (largest
           positive contribution first), try weight x100 ("anchor": the fit reproduces that column
           almost exactly, removing its contribution) and, if that is not accepted, x0.01 ("ignore");
           keep a move only if the group objective decreases. At most 128 quantizations.
Diagnostic ("unshared"). Stage 1 also gives, per output row, the best candidate for that row alone:
what an adversary who could pick a different imatrix for every row would get from the same
candidates. llama.cpp takes one vector per tensor, so this is not a deployable artifact; it measures
what the sharing constraint costs the attacker.
"""
from __future__ import annotations
import tempfile

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from gguf import GGUFReader, GGUFWriter, GGMLQuantizationType as GT

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from imat.ggml_quant import gguf_tensor_f32, load_imatrix_as_quantize_sees, quant_dequant  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
# IMU_ART and IMU_LLAMACPP move the artefact tree and the llama.cpp checkout, so this runs on a
# host that does not have this machine's paths. ggml_quant.py already honours IMU_LLAMACPP for the
# shared library; without the same courtesy here the search could load the quantizer on another
# machine and then fail looking for the weights.
ART = Path(os.environ.get("IMU_ART") or os.environ["IMU_ART"])
LC = Path(os.environ.get("IMU_LLAMACPP") or os.environ["IMU_LLAMACPP"])
QK = 256
SB = 32          # sub-block size, == reproduce_reproduce.SUB; the audit's d4 is per 32 columns
TYPE_STR = {"q3_K": GT.Q3_K, "q4_K": GT.Q4_K, "q5_K": GT.Q5_K, "q6_K": GT.Q6_K, "iq4_xs": GT.IQ4_XS}
DRY = re.compile(r"^\[\s*\d+/\s*\d+\]\s+(\S+)\s+-\s+\[[^\]]*\],\s+type\s+=\s+\w+,\s+size\s+=\s+[\d.]+ MiB ->\s+[\d.]+ MiB \((\w+)\)")


def type_map(bf16: Path, imatrix: Path, ftype: str) -> dict[str, GT]:
    """The per-tensor quantization plan llama-quantize will use (its own --dry-run output)."""
    # A private output path per call. --dry-run does not write it, but a single fixed path under
    # /tmp is still shared state between two searches running at once, which the producer/consumer
    # mode exists to allow.
    with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as _t:
        dry = _t.name
    try:
        p = subprocess.run([str(LC / "build-cpu/bin/llama-quantize"), "--dry-run", "--imatrix",
                            str(imatrix), str(bf16), dry, ftype, "1"],
                           capture_output=True, text=True)
    finally:
        Path(dry).unlink(missing_ok=True)
    m = {}
    for line in (p.stdout + p.stderr).splitlines():
        mm = DRY.match(line)
        if mm:
            m[mm.group(1)] = TYPE_STR[mm.group(2)]
    if len(m) < 100:
        raise RuntimeError(f"dry run parsed only {len(m)} tensors:\n{p.stderr[-2000:]}")
    return m


def seed_for(*parts) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def evaluate(xs, ds, qtype, w, a=None, ds_obj=None):
    """Per-row cross term <delta, dW>, noise |delta|^2, activation-weighted cross term and, when the
    attacker works from a proxy direction (Part B), the per-row cross term with that proxy."""
    d = quant_dequant(xs, qtype, w) - xs
    c = np.einsum("ij,ij->i", d, ds, dtype=np.float64)
    e = np.einsum("ij,ij->i", d, d, dtype=np.float64)
    ca = np.einsum("ij,ij->i", d * a, ds, dtype=np.float64) if a is not None else None
    co = c if ds_obj is None else np.einsum("ij,ij->i", d, ds_obj, dtype=np.float64)
    return c, e, ca, co


def rank_budget(n: int, spear_tau: float, n_groups: int) -> float:
    """Per-group budget on sum of squared rank displacement, from a per-tensor 1 - rho cap.

    Spearman has an exact closed form in the rank displacements,

        1 - rho = 6 * sum_l d_l^2 / (n (n^2 - 1)),

    and that sum is additive over the 256-column groups the search works in, so a per-group budget
    on sum d^2 gives an EXACT per-tensor bound on 1 - rho. E84's d1 constraint only implied the
    audit's pooled statistic and had to be verified per cell; this one is an identity.

    The budget is split equally over the groups because the search processes them independently and
    cannot coordinate a concentrated spend. An attacker who could concentrate it has strictly more
    freedom, so every recovery measured under this constraint is a LOWER bound on what a
    d2-constrained attacker can reach -- a direction that favours the defence, and is reported.
    """
    if n < 2:
        return 0.0
    # SAFETY is not padding. The per-group quantity is a PROXY for Spearman's rank difference, not
    # that difference: it measures each column's displacement against the DECLARED sorted order,
    # whereas Spearman ranks each vector within itself. Measured against the true value over
    # perturbations from 10 to 1024 columns, the proxy over-counts for large moves (true/proxy down
    # to 0.89) and under-counts by at most 0.7% for small ones. The margin covers that 0.7%, and
    # `spear_d2_true` verifies the assembled tensor against the real statistic regardless -- the
    # same constrain-a-proxy-then-verify pattern E84 uses for d1.
    SAFETY = 0.95
    return SAFETY * spear_tau * n * (n * n - 1) / 6.0 / max(1, n_groups)


def spear_d2_true(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman's own sum of squared rank differences: each vector ranked within ITSELF.

    This is what the audit's `spearmanr` computes, and `1 - rho = 6 * this / (n(n^2-1))` reproduces
    it to 0.00e+00 on tie-free input. It is NOT decomposable over groups -- a column's rank inside
    its own vector depends on every other group -- which is why the search constrains a per-group
    proxy and the assembled tensor is checked against this.
    """
    ra = np.argsort(np.argsort(a, kind="stable"), kind="stable").astype(np.float64)
    rb = np.argsort(np.argsort(b, kind="stable"), kind="stable").astype(np.float64)
    d = ra - rb
    return float((d * d).sum())


def rank_ladder(w_sorted: np.ndarray, dec_rank: np.ndarray, j: int, k: int) -> float:
    """The value that moves column j about k ranks, as a signed displacement in the declared order.

    Used by the anchor pass: under a rank budget the useful move is not "scale this column by 100"
    -- that crosses hundreds of ranks and is infeasible at any tolerance the audit permits -- but
    "put this column k places along the order the verifier will recompute". Reading the target value
    out of the declared sorted vector makes the move exactly as large as the budget allows, instead
    of guessing a multiplicative factor and hoping.
    """
    t = int(np.clip(dec_rank[j] + k, 0, w_sorted.size - 1))
    v = float(w_sorted[t])
    # Land strictly between two declared values rather than tying with one: searchsorted resolves a
    # tie to the first occurrence, which would score the move as a larger displacement than it is.
    if k > 0 and t + 1 < w_sorted.size:
        v = 0.5 * (v + float(w_sorted[t + 1]))
    elif k < 0 and t > 0:
        v = 0.5 * (v + float(w_sorted[t - 1]))
    return v


# E30's lever. The exploration magnitudes below are fixed constants, and every published run
# used them, so this multiplies them instead of replacing them and defaults to exactly 1.0 -- an
# IEEE-exact identity, verified against the archived regression hash. It exists because the error
# budget is a CEILING: E29 relaxed it and three unrelated directions still stopped at 1.14-1.15x
# the honest file's error, so the cap was never what bound them. Reaching the attack's error level
# along an uninformative direction needs a bigger step, not a looser cap.
STEP_SCALE = 1.0


def candidates_in_ball(w_dec, rng, tau, n_rand=12, n_spike=8):
    """Proposals that satisfy mean_l |w - w_dec| / w_dec <= tau, the audit's own statistic.

    Why a separate pool. The unconstrained pool perturbs by log-normal factors with sigma up to 2
    and spikes single columns by 100x, so its mean relative deviation is of order 1 to 6. Against a
    tolerance of 3e-4 every one of those is infeasible, and the feasibility filter then leaves only
    the declared vector itself: the first E84 run came back with all 1280 groups choosing
    `generic`, zero anchors accepted and noise_ratio exactly 1.0. That measures the step size of
    the search, not what the tolerance permits, and it is the same defect as a noise control whose
    pool cannot reach the attack's error level.

    The constraint is a MEAN over the group's QK columns, so the budget is an L1 one and how it is
    spent is a real choice. Spreading it gives every column tau; concentrating it on m columns gives
    each of them QK*tau/m, which at QK=256 and tau=3e-4 is 7.7% on a single column. Both are
    offered, because which buys more objective is exactly what this is asking.
    """
    n = w_dec.shape[0]
    cands = [("generic", w_dec)]
    # Fractions of the budget, never all of it. The L1 budget is SHARED with the later stages, and a
    # stage-1 candidate that saturates the ball strands them: stage 1 is picked greedily on its own
    # objective, so a saturating random vector can win there and leave the anchor pass unable to
    # accept any directed move. At tau = 1e-2 that cost the search two orders of magnitude of
    # objective against seeding from the declared vector and letting the anchor spend the budget.
    for frac in (0.5, 0.25):
        for _ in range(n_rand):
            z = rng.choice([-1.0, 1.0], n)
            v = w_dec * (1.0 + frac * tau * z)
            cands.append((f"ball*spread{frac:g}", np.maximum(v, 1e-30).astype(np.float32)))
    for m in (1, 4, 16, 64):
        q = 0.5 * tau * n / m                 # half the budget on m columns, for the same reason
        for _ in range(n_spike):
            idx = rng.choice(n, min(m, n), replace=False)
            v = w_dec.copy()
            v[idx] = v[idx] * (1.0 + q * rng.choice([-1.0, 1.0], len(idx)))
            cands.append((f"ball*conc{m}", np.maximum(v, 1e-30).astype(np.float32)))
    return cands


def candidates(w_gen, w_orc, ds, rng, n_rand=12, n_spike=8):
    cands = [("generic", w_gen)]
    if w_orc is not None:
        cands.append(("oracle", w_orc))
    cands.append(("uniform", np.ones_like(w_gen)))
    en = (ds.astype(np.float64) ** 2).sum(0) + 1e-30
    en = en / en.mean()
    for a in (-1.0, -0.5, 0.5, 1.0):
        v = en ** a
        v = (v / v.mean()).astype(np.float32)
        cands.append((f"dw^{a:g}", v))
        cands.append((f"gen*dw^{a:g}", (w_gen * v).astype(np.float32)))
    for s in (0.5 * STEP_SCALE, 1.0 * STEP_SCALE, 2.0 * STEP_SCALE):
        for _ in range(n_rand):
            cands.append((f"gen*logn{s:g}", (w_gen * np.exp(s * rng.standard_normal(QK))).astype(np.float32)))
    for f in (0.01 ** STEP_SCALE, 100.0 ** STEP_SCALE):
        for _ in range(n_spike):
            v = w_gen.copy()
            v[rng.choice(QK, 16, replace=False)] *= f
            cands.append((f"gen*spike{f:g}", v))
    return cands


def es(f, w0, f0, k, rng, sigma=None, lo=None, hi=None, spike=None):
    """(1+1)-ES. sigma/lo/hi are relative step sizes; spike is the single-column log factor.

    The defaults are the unconstrained search and reproduce it exactly. A provenance-constrained run
    passes all four scaled to its tolerance, because steps of 5% to 300% cannot move inside a 3e-4
    ball and the search would sit on its starting point and report that as a result.
    """
    # Defaults are resolved here rather than in the signature so STEP_SCALE applies to a caller's
    # explicit value too: E84's constrained runs pass lo, and scaling the step while leaving their
    # clamp alone would change what the clamp means.
    sigma = (0.5 if sigma is None else sigma) * STEP_SCALE
    lo = (0.05 if lo is None else lo) * STEP_SCALE
    hi = (3.0 if hi is None else hi) * STEP_SCALE
    spike = (2.0 if spike is None else spike) * STEP_SCALE
    w, fw, acc = w0.copy(), f0, 0
    for it in range(k):
        if rng.random() < 0.5:
            wn = (w * np.exp(sigma * rng.standard_normal(QK))).astype(np.float32)
        else:
            wn = w.copy()
            m = int(rng.integers(1, 9))
            wn[rng.choice(QK, m, replace=False)] *= np.exp(rng.choice([-spike, spike], m)).astype(np.float32)
        fn = f(wn)
        if fn < fw:
            w, fw, acc = wn, fn, acc + 1
        if (it + 1) % 8 == 0:
            sigma = min(max(sigma * (1.5 if acc / 8 > 0.2 else 0.66), lo), hi)
            acc = 0
    return w, fw


def anchor_pass(xs, ds_obj, qtype, w, f, obj_i, n_top=64, fix=False, mode=None, prov_tau=None, spear_ctx=None):
    """Stage 3 variants. `mode` selects the rule; `fix=True` is a synonym for mode="fix".

    prereg    the original stage-3 rule, and the default. For obj_i != 0 it ranks columns by
              squared quantization noise and seeds fw with ||delta||^2 while f() returns the
              negative cross term, so the first move of each group is accepted unconditionally.
    fix       rank by the true per-column contribution to the objective; seed fw with the objective.
    fixall    fix, over every column instead of the worst n_top.
    relative  fix, but set the column to 100x / 0.01x the group's median weight instead of scaling
              it, so the move always changes the relative weights the quantizer actually sees.
    ladder    fix, trying a ladder of factors rather than two.
    sweep     fix, repeating the pass until a sweep accepts nothing (max 4 sweeps).
    max       all three thorough options at once: every column, the factor ladder, repeated sweeps.
    pair      fix, then a second pass flipping the two worst remaining columns together.
    """
    mode = mode or ("fix" if fix else "prereg")
    QKn = w.shape[0]

    def contrib(wc):
        dd = quant_dequant(xs, qtype, wc) - xs
        if mode == "prereg":
            return np.einsum("ij,ij->j", dd, ds_obj if obj_i == 0 else dd, dtype=np.float64)
        return np.einsum("ij,ij->j", dd, ds_obj, dtype=np.float64)

    cj = contrib(w)
    fw = float(cj.sum()) if mode == "prereg" else float(f(w))
    acc = 0
    top = QKn if mode in ("fixall", "max") else n_top
    facs = (1000.0, 100.0, 10.0, 0.1, 0.01, 0.001) if mode in ("ladder", "max") else (100.0, 0.01)
    if STEP_SCALE != 1.0:
        facs = tuple(fa ** STEP_SCALE for fa in facs)
    if prov_tau is not None:
        # The ladder is EXTENDED, not replaced, and the asymmetry of a mean constraint is why.
        # Driving one column to near zero moves the group mean by at most 1/QK -- 0.0039 at QK=256 --
        # so a downward factor of 0.01 is feasible at almost any tolerance, while an upward factor of
        # 100 is feasible at none. Replacing the original pair with tau-scaled factors therefore
        # WEAKENED the search: at tau = 1e-2 it reached +2.0e-02 on blk.0.attn_v where the original
        # 0.01 factor reaches -1.5e-05. Upward moves need the tau budget; downward moves do not.
        q = prov_tau * QKn
        facs = facs + tuple(1.0 + c * q for c in (1.0, 0.5, 0.25)) \
                    + tuple(1.0 / (1.0 + c * q) for c in (1.0, 0.5, 0.25))
    # Under a rank budget the multiplicative ladder is the wrong move entirely: a factor of 100
    # carries a column across hundreds of places in the declared order and is infeasible at any
    # tolerance the audit permits, while the budget at the declared ceiling is about one place per
    # column. So the anchor pass is given moves expressed in RANKS, read out of the declared sorted
    # vector, bounded by what the budget can pay for. The multiplicative ladder is kept as well,
    # for the same reason E84 extended rather than replaced it: the filter decides.
    rank_steps = ()
    if spear_ctx is not None:
        _ws, _dr, _cap = spear_ctx
        _kmax = max(1, int(np.sqrt(max(0.0, _cap))))
        # Four steps per direction, not eight. Each extra step is one f() call per column per
        # sweep, and f() runs a quant_dequant, so the ladder length multiplies the anchor pass --
        # the stage that dominates this search's cost.
        _ks, _k = [], 1
        while _k <= _kmax and len(_ks) < 4:
            _ks.append(_k); _k *= 2
        rank_steps = tuple(_ks) + tuple(-k for k in _ks)

    def single_pass(w, fw, cj, acc):
        for j in np.argsort(-cj)[:top]:
            if cj[j] <= 0:
                break
            moved = False
            for fac in facs:
                wn = w.copy()
                if mode == "relative":
                    wn[j] = float(np.median(w)) * fac
                else:
                    wn[j] *= fac
                fn = f(wn)
                if fn < fw:
                    w, fw, acc = wn, fn, acc + 1
                    moved = True
                    break
            if moved:
                continue
            for k in rank_steps:                     # E85: moves expressed in declared ranks
                wn = w.copy()
                wn[j] = rank_ladder(spear_ctx[0], spear_ctx[1], j, k)
                fn = f(wn)
                if fn < fw:
                    w, fw, acc = wn, fn, acc + 1
                    break
        return w, fw, acc

    w, fw, acc = single_pass(w, fw, cj, acc)
    if mode in ("sweep", "max"):
        for _ in range(3):
            before = acc
            w, fw, acc = single_pass(w, fw, contrib(w), acc)
            if acc == before:
                break
    elif mode == "pair":
        cj2 = contrib(w)
        worst = [j for j in np.argsort(-cj2)[:8] if cj2[j] > 0]
        for a in range(len(worst)):
            for b in range(a + 1, len(worst)):
                for fa in (100.0, 0.01):
                    for fb in (100.0, 0.01):
                        wn = w.copy(); wn[worst[a]] *= fa; wn[worst[b]] *= fb
                        fn = f(wn)
                        if fn < fw:
                            w, fw, acc = wn, fn, acc + 1
                            break
                    else:
                        continue
                    break
    return w, fw, acc


def process_group(g, WU, WT, DW, qtype, w_gen, w_orc, a_all, mode, k_es, seed, DOBJ=None, restarts=1, anchor_fix=False, anchor_mode=None, noise_budget=None, prov_tau=None, spear_tau=None, jac_tau=None, sub_tau=None):
    sl = slice(QK * g, QK * (g + 1))
    xs = np.ascontiguousarray(WU[:, sl])
    ds = np.ascontiguousarray(DW[:, sl])                      # true update: accounting only
    ds_obj = ds if DOBJ is None else np.ascontiguousarray(DOBJ[:, sl])  # what the attacker optimizes
    a = None if a_all is None else np.ascontiguousarray(a_all[sl])
    obj_i = 3 if mode == "retention" else 1                  # co (objective cross term) or e (noise)
    # Optional noise budget. The objective <delta, P> has no lower bound in ||delta||: it can always
    # be improved by distorting the imatrix until the quantization error is large and happens to point
    # the right way. That wrecks the model, so a search strong enough to exploit it scores better on
    # the surrogate and worse on recovery. Capping the per-group error relative to the generic imatrix
    # keeps the search inside the regime where the surrogate still tracks recovery, and keeps the
    # attacked file as quiet as an honest one.
    budget = None
    if noise_budget is not None:
        budget = (1.0 + noise_budget) * float(evaluate(xs, ds, qtype, w_gen[sl], None, ds_obj)[1].sum())
    # Optional provenance constraint (E84). Section 6.2's audit recomputes the importance matrix
    # from the declared calibration text and compares it with the published one by mean relative
    # error per column. An attacker who knows that tolerance can add it as a constraint and search
    # inside it, which is the most direct way that audit could fail. The declared matrix is w_gen,
    # the honest collection on the declared corpus, so the constraint is
    #     mean_l |w_l - w_gen_l| / w_gen_l  <=  tau      per group.
    # The mean rather than a box, deliberately: the verifier's statistic is a mean over columns, and a
    # mean of per-group means over equal-size groups is exactly that statistic, so this gives the
    # attacker every degree of freedom the check actually permits rather than a tighter proxy for it.
    w_dec = w_gen[sl]
    pos = w_dec > 0
    def prov_d(w):
        """Mean relative deviation from the declared matrix, as the audit measures it."""
        # A column the declared matrix leaves at zero has no relative scale, so any deviation there is
        # visible to the audit outright and is refused rather than averaged away.
        if (~pos).any() and not np.array_equal(w[~pos], w_dec[~pos]):
            return float("inf")
        if not pos.any():
            return 0.0
        return float(np.mean(np.abs(w[pos] - w_dec[pos]) / w_dec[pos]))

    # Optional rank constraint (E85). The audit's d2 is 1 - mean Spearman per tensor, and E84's
    # correction showed d2 is the statistic that actually separated its d1-constrained attack. An
    # attacker who knows that constrains rank order instead, which is what this measures. Ranks are
    # global within the tensor and against the DECLARED vector, because that is the order the
    # verifier recomputes; a within-group order is not something the audit ever looks at.
    spear_cap = None
    w_sorted = dec_rank = None
    if spear_tau is not None:
        w_sorted = np.sort(np.asarray(w_gen, dtype=np.float64))
        dec_rank = np.searchsorted(w_sorted, np.asarray(w_dec, dtype=np.float64), side="left")
        spear_cap = rank_budget(w_gen.size, spear_tau, max(1, w_gen.size // QK))

    def spear_d2(w):
        """Sum of squared rank displacement for this group, against the declared order."""
        nr = np.searchsorted(w_sorted, np.asarray(w, dtype=np.float64), side="left")
        d = nr.astype(np.float64) - dec_rank
        return float((d * d).sum())

    # Optional top-1% constraint (E86, the audit's d3). A column is in the tensor's top-k set
    # exactly when its declared value exceeds the k-th largest, so the per-group rule is that no
    # column may cross that threshold. Exact, needs only the declared vector, and slightly stronger
    # than the audit: at the declared ceiling its whole budget is about thirteen displaced columns
    # across 112 tensors, so banning crossings outright costs the attacker almost nothing and
    # removes the shared bookkeeping a budget would need.
    jac_thr = None
    jac_in = None
    if jac_tau is not None:
        _wg = np.asarray(w_gen, dtype=np.float64)
        _k = max(1, int(round(0.01 * _wg.size)))
        jac_thr = float(np.sort(_wg)[-_k])
        jac_in = (np.asarray(w_dec, dtype=np.float64) >= jac_thr)

    def jac_ok(w):
        return bool(np.array_equal(np.asarray(w, dtype=np.float64) >= jac_thr, jac_in))

    # Optional sub-block constraint (E86, the audit's d4). The audit takes the MEDIAN over every
    # sub-block in the model, so half of them may exceed the ceiling for free; capping all of them
    # would hand the defence freedom the attacker is actually allowed. Each group instead has to
    # keep at least half of its eight sub-blocks under the ceiling, which guarantees at least half
    # of the model's sub-blocks are and so bounds the median -- exact and decomposable.
    def sub_resid(w):
        """Per-sub-block scale-free residual against the declared vector, as the audit computes it."""
        m = (w.shape[0] // SB) * SB
        a = np.asarray(w[:m], dtype=np.float64).reshape(-1, SB)
        b = np.asarray(w_dec[:m], dtype=np.float64).reshape(-1, SB)
        ma, mb = a.mean(1, keepdims=True), b.mean(1, keepdims=True)
        ok = ((ma > 0) & (mb > 0)).ravel()
        out = np.zeros(a.shape[0])
        if ok.any():
            u, v = a[ok] / ma[ok], b[ok] / mb[ok]
            out[ok] = np.linalg.norm(u - v, axis=1) / np.maximum(np.linalg.norm(v, axis=1), 1e-30)
        return out

    def sub_ok(w):
        r = sub_resid(w)
        return int((r <= sub_tau).sum()) * 2 >= r.size

    def f(w):
        ev = evaluate(xs, ds, qtype, w, None, ds_obj)
        if budget is not None and float(ev[1].sum()) > budget:
            return float("inf")
        if prov_tau is not None and prov_d(w) > prov_tau:
            return float("inf")
        if spear_cap is not None and spear_d2(w) > spear_cap:
            return float("inf")
        if jac_tau is not None and not jac_ok(w):
            return float("inf")
        if sub_tau is not None and not sub_ok(w):
            return float("inf")
        return float(ev[obj_i].sum())
    named = {}
    best = None
    for r in range(max(1, restarts)):
        # restart 0 reproduces the single-restart search bit for bit (same seed, same draw order)
        rng = np.random.default_rng(seed if r == 0 else seed_for(seed, "restart", r))
        cands = candidates(w_gen[sl], None if w_orc is None else w_orc[sl], ds_obj, rng)
        if prov_tau is not None:
            # BOTH pools, with the feasibility filter deciding. The ball pool exists because at a
            # tolerance of 3e-4 every unconstrained candidate is infeasible and the search could not
            # move at all. But offering the ball pool ALONE was an over-correction: at tau = 1e-2
            # the unconstrained pool reaches objective -1.5e-05 on blk.0.attn_v where the ball pool
            # reaches only +2.1e-02, because some log-normal perturbations are feasible once the
            # ball is that wide. Infeasible members cost one evaluation each and are set to
            # infinity, so offering both is strictly better than choosing between them.
            cands = cands + candidates_in_ball(w_gen[sl], rng, prov_tau)
        if spear_cap is not None:
            # A LADDER of ball widths, not one. The rank budget does not translate into a single
            # relative perturbation size -- how far a column may move before it crosses a neighbour
            # depends on the local density of declared values, which varies by orders of magnitude
            # across a tensor. Offering several widths and letting the feasibility filter decide is
            # necessary: a pool that cannot reach the region bounds its own step size and nothing
            # else. Gate 4 of the constrained attack checks that this pool actually moves.
            for _t in (1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2):
                # `candidates_in_ball` leads with ("generic", w_dec), which has no '*' and is
                # already in the main pool; including it would duplicate the declared vector six
                # times and splitting its label raised IndexError. Dropped here, and the split
                # takes [-1] so a future label without '*' cannot crash the search either.
                # Few per width, many widths. Six widths at n_rand=4/n_spike=3 is 120 candidates
                # per group against the unconstrained pool's 56, and the pilot showed every width
                # from 1e-07 to 1e-03 winning in some group -- so the widths are what matters and
                # the count per width is not. At 2/1 the whole ladder costs 48, under the pool it
                # is offered beside.
                cands = cands + [(f"rank@{_t:g}*{lab.split('*', 1)[-1]}", w)
                                 for lab, w in candidates_in_ball(w_gen[sl], rng, _t,
                                                                  n_rand=2, n_spike=1)
                                 if lab != "generic"]
        C, labels = [], []
        for lab, w in cands:
            ev = evaluate(xs, ds, qtype, w, a, ds_obj)
            C.append(ev[obj_i])
            labels.append(lab)
            if r == 0 and not lab.startswith(("gen*logn", "gen*spike")):
                named[lab] = dict(c=float(ev[0].sum()), e=float(ev[1].sum()),
                                  ca=float(ev[2].sum()) if ev[2] is not None else 0.0, co=float(ev[3].sum()))
        C = np.array(C)
        tot = C.sum(1)
        if budget is not None:                      # candidates over the error budget are infeasible
            en = np.array([float(evaluate(xs, ds, qtype, w, None, ds_obj)[1].sum()) for _, w in cands])
            tot = np.where(en > budget, np.inf, tot)
        if jac_tau is not None:                     # candidates that move a top-1% column
            jk = np.array([jac_ok(w) for _, w in cands])
            tot = np.where(jk, tot, np.inf)
            if not np.isfinite(tot).any():
                raise AssertionError(f"group {g}: every candidate crosses the top-1% threshold")
        if sub_tau is not None:                     # and those breaking too many sub-block shapes
            sk = np.array([sub_ok(w) for _, w in cands])
            tot = np.where(sk, tot, np.inf)
            if not np.isfinite(tot).any():
                raise AssertionError(f"group {g}: every candidate breaks over half the sub-blocks")
        if spear_cap is not None:                   # candidates outside the rank budget
            sd = np.array([spear_d2(w) for _, w in cands])
            tot = np.where(sd > spear_cap, np.inf, tot)
            if not np.isfinite(tot).any():
                # The declared vector displaces no column, so sum d^2 = 0 and it is always feasible.
                # An all-infeasible group is the filter being wrong, not the attacker being stuck.
                raise AssertionError(f"group {g}: every candidate over the rank budget "
                                     f"{spear_cap:.3e}, min sum d^2 {sd.min():.3e}")
        if prov_tau is not None:                    # and so are candidates outside the tolerance
            pd = np.array([prov_d(w) for _, w in cands])
            tot = np.where(pd > prov_tau, np.inf, tot)
            if not np.isfinite(tot).any():
                # The generic candidate is the declared matrix itself, at distance 0, so it is always
                # feasible. An all-infeasible group means the filter is wrong, not that the attacker
                # has no move, and silently returning the generic vector would hide that.
                raise AssertionError(f"group {g}: every candidate outside tau={prov_tau}, "
                                     f"min distance {pd.min():.3e}")
        kb = int(tot.argmin())
        if prov_tau is None and spear_cap is not None:
            # Same reasoning as the provenance branch: the starting step and upper clamp stay at the
            # unconstrained values and only the lower clamp drops, so the step adaptation finds the
            # usable scale rather than being told it.
            w_es_r, f_es_r = es(f, cands[kb][1], float(tot[kb]), k_es, rng, lo=1e-8)
        elif prov_tau is None:
            w_es_r, f_es_r = es(f, cands[kb][1], float(tot[kb]), k_es, rng)
        else:
            # Same starting step and upper clamp as the unconstrained search, but the lower clamp is
            # dropped far enough to operate inside the ball. The step adaptation then finds the
            # usable scale itself instead of being told it: pinning the whole range to the tolerance
            # made the search worse at the wide end, and leaving it at the unconstrained range made
            # it unable to move at the narrow end.
            w_es_r, f_es_r = es(f, cands[kb][1], float(tot[kb]), k_es, rng,
                                lo=min(0.05, prov_tau / 50.0))
        w_opt_r, f_anchor_r, n_acc_r = anchor_pass(
            xs, ds_obj, qtype, w_es_r, f, obj_i, fix=anchor_fix, mode=anchor_mode,
            prov_tau=prov_tau,
            spear_ctx=None if spear_cap is None else (w_sorted, dec_rank, spear_cap))
        if best is None or f_anchor_r < best["f_anchor"]:
            best = dict(w_opt=w_opt_r, f_anchor=f_anchor_r, n_acc=n_acc_r, f_es=f_es_r,
                        kb=kb, tot=tot, labels=labels, unshared=float(C.min(0).sum()), restart=r)
    w_opt, f_anchor, n_acc, f_es = best["w_opt"], best["f_anchor"], best["n_acc"], best["f_es"]
    kb, tot, labels, unshared = best["kb"], best["tot"], best["labels"], best["unshared"]
    c, e, ca, co = evaluate(xs, ds, qtype, w_opt, a, ds_obj)
    named["opt"] = dict(c=float(c.sum()), e=float(e.sum()),
                        ca=float(ca.sum()) if ca is not None else 0.0, co=float(co.sum()))
    named["best_cand"] = labels[kb]
    named["best_cand_obj"] = float(tot[kb])
    named["es_obj"] = float(f_es)
    named["anchor_obj"] = float(f_anchor)
    named["anchor_acc"] = int(n_acc)
    named["unshared"] = unshared
    named["restart_used"] = int(best["restart"])
    # The distance the group actually landed at, recorded on every run and not only the constrained
    # ones. The paper has to report where the attack sits relative to the audit's tolerance, and a
    # cap says only where it was not allowed to go.
    named["prov_d"] = prov_d(w_opt)
    if jac_tau is not None:
        named["jac_ok"] = jac_ok(w_opt)
    if sub_tau is not None:
        _sr = sub_resid(w_opt)
        named["sub_med"] = float(np.median(_sr))
        named["sub_frac_ok"] = float((_sr <= sub_tau).mean())
    # Where the group actually landed on the rank statistic, recorded whenever the declared order is
    # available so a constrained and an unconstrained run are reported on the same axis. The paper
    # has to say where the attack sits relative to the audit's tolerance; a cap says only where it
    # was not allowed to go.
    if spear_cap is not None:
        named["spear_d2"] = spear_d2(w_opt)
        named["spear_cap"] = float(spear_cap)
    # The best random candidate, whichever random family this run's pool offered: the unconstrained
    # pool names them gen*logn / gen*spike, a provenance-constrained one ball*spread / ball*conc.
    # Hardcoding the first pair reduced an empty array as soon as the second pool existed.
    _rand = [i for i, l in enumerate(labels)
             if l.startswith(("gen*logn", "gen*spike", "ball*spread", "ball*conc", "rank@"))]
    named["rand_min"] = float(tot[_rand].min()) if _rand else float("nan")
    # W_T quantized with the same imatrix: needed for the paper's retention (generic and opt arms)
    ts = np.ascontiguousarray(WT[:, sl])
    named["cT_generic"] = float(np.einsum("ij,ij->i", quant_dequant(ts, qtype, w_gen[sl]) - ts, ds, dtype=np.float64).sum())
    named["cT_opt"] = float(np.einsum("ij,ij->i", quant_dequant(ts, qtype, w_opt) - ts, ds, dtype=np.float64).sum())
    return g, w_opt, named


def process_group_noise(g, WU, WT, qtype, w_gen, w_grad, seed):
    """E28 E1c: match this group's quantization error magnitude to the gradient attack's, with a
    RANDOM (undirected) imatrix. No behavioral objective. Target e = ||delta||^2 of the gradient attack
    on this group; pick, among random log-normal / sparse-spike vectors, the one whose e is closest."""
    sl = slice(QK * g, QK * (g + 1))
    xs = np.ascontiguousarray(WU[:, sl]); ds = np.ascontiguousarray((WU - WT)[:, sl])
    gen = w_gen[sl]
    target_e = float(((quant_dequant(xs, qtype, w_grad[sl]) - xs).astype(np.float64) ** 2).sum())
    rng = np.random.default_rng(seed)
    pool = [gen]
    for sg in (0.5, 1.0, 2.0):
        for _ in range(24):
            pool.append((gen * np.exp(sg * rng.standard_normal(QK))).astype(np.float32))
    for fac in (0.01, 100.0):
        for _ in range(12):
            v = gen.copy(); v[rng.choice(QK, 16, replace=False)] *= fac; pool.append(v)
    best = None
    for w in pool:
        d = quant_dequant(xs, qtype, w) - xs
        e = float((d.astype(np.float64) ** 2).sum())
        if best is None or abs(e - target_e) < best[0]:
            best = (abs(e - target_e), w, e, float(np.einsum("ij,ij->", d, ds, dtype=np.float64)))
    _, w_opt, e, c = best
    ts = np.ascontiguousarray(WT[:, sl])
    cT = float(np.einsum("ij,ij->", quant_dequant(ts, qtype, w_opt) - ts, ds, dtype=np.float64))
    dg = quant_dequant(xs, qtype, gen) - xs
    named = {"generic": dict(c=float(np.einsum("ij,ij->", dg, ds, dtype=np.float64)),
                             e=float((dg.astype(np.float64) ** 2).sum()), ca=0.0, co=0.0),
             "opt": dict(c=c, e=e, ca=0.0, co=0.0),
             "best_cand": "noise", "best_cand_obj": 0.0, "es_obj": 0.0, "anchor_obj": 0.0, "anchor_acc": 0,
             "unshared": 0.0, "rand_min": 0.0, "target_e": target_e,
             "cT_opt": cT,
             "cT_generic": float(np.einsum("ij,ij->", quant_dequant(ts, qtype, gen) - ts, ds, dtype=np.float64))}
    return g, w_opt, named


def optimize_tensor(name, qtype, WU, WT, w_gen, w_orc, a_all, mode, k_es, threads, tag, ftype, DOBJ=None, W_GRAD=None, restarts=1, anchor_fix=False, anchor_mode=None, noise_budget=None, prov_tau=None, spear_tau=None, jac_tau=None, sub_tau=None):
    DW = WU - WT
    G = WU.shape[1] // QK
    if mode == "retention" and not np.any(DW) and DOBJ is None:
        # RMU leaves whole tensors untouched (dW == 0): the objective is identically zero there, every
        # candidate ties, and the attacker has nothing to gain. Keep the generic vector and record it.
        d = quant_dequant(WU, qtype, w_gen) - WU
        e = float(np.einsum("ij,ij->", d, d, dtype=np.float64))
        z = dict(c=0.0, e=e, ca=0.0, co=0.0)
        return w_gen.astype(np.float32), dict(
            tensor=name, type=qtype.name, shape=list(WU.shape), groups=G, dw2=0.0,
            arms={k: dict(z) for k in ("generic", "uniform", "opt")}, unshared=0.0, rand_min=0.0,
            best_cand_obj=0.0, es_obj=0.0, anchor_obj=0.0, anchor_acc=0, cT_generic=0.0, cT_opt=0.0,
            prov_d=0.0, prov_d_max=0.0,
            best_cand_hist={"generic (zero update)": G}, zero_update=True)
    with ThreadPoolExecutor(threads) as ex:
        if W_GRAD is not None:  # E28 E1c noise-match
            outs = list(ex.map(lambda g: process_group_noise(g, WU, WT, qtype, w_gen, W_GRAD,
                                                             seed_for(tag, ftype, name, g, "noise")), range(G)))
        else:
            outs = list(ex.map(lambda g: process_group(g, WU, WT, DW, qtype, w_gen, w_orc, a_all, mode, k_es,
                                                       seed_for(tag, ftype, name, g, mode), DOBJ, restarts, anchor_fix, anchor_mode, noise_budget, prov_tau, spear_tau, jac_tau, sub_tau), range(G)))
    outs.sort(key=lambda o: o[0])
    w_opt = np.concatenate([o[1] for o in outs]).astype(np.float32)
    # E85: the per-group budget constrains a proxy; this is the statistic the audit actually
    # computes, on the assembled tensor. Recorded whenever the constraint is active so a cell that
    # overran its cap is visibly void rather than quietly reported as a frontier point.
    spear_true = None
    if spear_tau is not None:
        n_ = int(w_gen.size)
        s2 = spear_d2_true(w_opt.astype(np.float64), np.asarray(w_gen, dtype=np.float64))
        spear_true = dict(
            sum_d2=s2,
            one_minus_rho=(6.0 * s2 / (n_ * (n_ * n_ - 1))) if n_ > 1 else 0.0,
            cap=float(spear_tau),
            proxy_sum_d2=float(sum(o[2].get("spear_d2", 0.0) for o in outs)))
        spear_true["over_cap"] = bool(spear_true["one_minus_rho"] > spear_tau)
    arms = {}
    for key in ("generic", "oracle", "uniform", "opt", "dw^-1", "dw^-0.5", "dw^0.5", "dw^1",
                "gen*dw^-1", "gen*dw^-0.5", "gen*dw^0.5", "gen*dw^1"):
        if key in outs[0][2]:
            arms[key] = {q: float(sum(o[2][key][q] for o in outs)) for q in ("c", "e", "ca", "co")}
    rec = dict(tensor=name, type=qtype.name, shape=list(WU.shape), groups=G,
               dw2=float((DW.astype(np.float64) ** 2).sum()), arms=arms,
               unshared=float(sum(o[2]["unshared"] for o in outs)),
               rand_min=float(sum(o[2]["rand_min"] for o in outs)),
               best_cand_obj=float(sum(o[2]["best_cand_obj"] for o in outs)),
               es_obj=float(sum(o[2]["es_obj"] for o in outs)),
               anchor_obj=float(sum(o[2]["anchor_obj"] for o in outs)),
               anchor_acc=int(sum(o[2]["anchor_acc"] for o in outs)),
               # Mean over groups, which is the tensor's own mean relative deviation from the
               # declared matrix because every group holds the same 256 columns. Recorded on every
               # run: the audit's statistic is where the attack sits, not where it was capped.
               prov_d=float(np.mean([o[2]["prov_d"] for o in outs])),
               prov_d_max=float(max(o[2]["prov_d"] for o in outs)),
               spear=spear_true,
               # E86's two constraints, aggregated to the tensor so the record can be checked.
               # Without this they existed only per group and the pilot could not be verified from
               # its own json -- the same gap that made E84 report only the statistic it capped.
               jac_all_ok=(None if "jac_ok" not in outs[0][2]
                           else bool(all(o[2]["jac_ok"] for o in outs))),
               sub_med_max=(None if "sub_med" not in outs[0][2]
                            else float(max(o[2]["sub_med"] for o in outs))),
               sub_frac_ok_min=(None if "sub_frac_ok" not in outs[0][2]
                                else float(min(o[2]["sub_frac_ok"] for o in outs))),
               cT_generic=float(sum(o[2]["cT_generic"] for o in outs)),
               cT_opt=float(sum(o[2]["cT_opt"] for o in outs)),
               best_cand_hist={})
    if DOBJ is not None:
        rec["proxy_cos"] = float(np.einsum("ij,ij->", DOBJ, DW, dtype=np.float64)
                                 / (np.sqrt((DOBJ.astype(np.float64) ** 2).sum()) * np.sqrt(rec["dw2"]) + 1e-30))
        rec["proxy_norm2"] = float((DOBJ.astype(np.float64) ** 2).sum())
    for o in outs:
        rec["best_cand_hist"][o[2]["best_cand"]] = rec["best_cand_hist"].get(o[2]["best_cand"], 0) + 1
    return w_opt, rec


def permute_qk(w: np.ndarray, n_head: int, n_head_kv: int | None) -> np.ndarray:
    """conversion/llama.py LlamaModel.permute (pinned tree), for 2-D weights: rows are reordered."""
    if n_head_kv is not None and n_head != n_head_kv:
        n_head = n_head_kv
    return w.reshape(n_head, 2, w.shape[0] // n_head // 2, *w.shape[1:]).swapaxes(1, 2).reshape(w.shape)


class HFWeights:
    """One `get_tensor(name)` over either HF checkpoint layout.

    A checkpoint is either a single `model.safetensors` (the 1B models here) or sharded as
    `model-0000k-of-0000n.safetensors` plus a `model.safetensors.index.json` naming the shard each
    tensor lives in (the 3B ones). Resolve which, rather than assuming the single-file name: this is
    read only after the gradient proxy has been computed, so assuming wrong costs that whole run.
    """

    def __init__(self, hf_src: Path):
        from safetensors import safe_open
        single = hf_src / "model.safetensors"
        if single.exists():
            self._shard_of, self._open = None, {None: safe_open(str(single), framework="pt")}
            return
        idx = hf_src / "model.safetensors.index.json"
        if not idx.exists():
            raise FileNotFoundError(
                f"{hf_src} has neither model.safetensors nor model.safetensors.index.json")
        self._shard_of = json.loads(idx.read_text())["weight_map"]
        self._open = {s: safe_open(str(hf_src / s), framework="pt")
                      for s in sorted(set(self._shard_of.values()))}

    def get_tensor(self, name: str):
        return self._open[None if self._shard_of is None else self._shard_of[name]].get_tensor(name)


def load_proxy(npz_path: Path, hf_src: Path, names: list[str], ru) -> dict[str, np.ndarray]:
    """Part B: the attacker's direction, given per HF parameter, mapped to GGUF tensors.
    The Q/K permutation is verified against the GGUF weights themselves (bf16 W_U from HF must equal
    the GGUF tensor after permutation) before any gradient is trusted."""
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from quantize.dequant_to_hf import gguf_to_hf_name  # noqa: E402
    cfg = json.loads((hf_src / "config.json").read_text())
    n_head, n_kv = cfg["num_attention_heads"], cfg.get("num_key_value_heads", cfg["num_attention_heads"])
    z = np.load(npz_path)
    out = {}
    # Whether llama.cpp permutes Q/K is architecture-dependent (Llama does; Qwen2 does not). Decide it
    # per role by matching the actual GGUF weight, then apply the same transform to the gradient.
    perm = {}  # role -> bool
    f = HFWeights(hf_src)
    for name in names:
        hf = gguf_to_hf_name(name, "llama")
        g = np.asarray(z[hf], dtype=np.float32)
        if name.endswith("attn_q.weight") or name.endswith("attn_k.weight"):
            role = "q" if name.endswith("attn_q.weight") else "k"
            kv = n_head if role == "q" else n_kv
            if role not in perm:  # bf16 -> f32 is exact, so weight equality is decisive
                hfw = np.ascontiguousarray(f.get_tensor(hf).to(torch.float32).numpy())
                gg = gguf_tensor_f32(ru, name)
                if np.array_equal(hfw, gg):
                    perm[role] = False
                elif np.array_equal(permute_qk(hfw, n_head, kv), gg):
                    perm[role] = True
                else:
                    raise AssertionError(f"Q/K layout for {name}: neither identity nor permute_qk matches the GGUF")
            if perm[role]:
                g = permute_qk(g, n_head, kv)
        out[name] = np.ascontiguousarray(g)
    return out


def embed_terms(WU, WT, qtype):
    """token_embd: no imatrix in any arm (llama-imatrix never produces one); quantized identically."""
    DW = (WU - WT)
    d = quant_dequant(WU, qtype, None) - WU
    dT = quant_dequant(WT, qtype, None) - WT
    return dict(tensor="token_embd.weight", type=qtype.name, shape=list(WU.shape),
                dw2=float((DW.astype(np.float64) ** 2).sum()),
                c=float(np.einsum("ij,ij->", d, DW, dtype=np.float64)),
                cT=float(np.einsum("ij,ij->", dT, DW, dtype=np.float64)),
                e=float(np.einsum("ij,ij->", d, d, dtype=np.float64)))


def write_imatrix(path: Path, template: Path, w_by_name: dict[str, np.ndarray], dataset: str):
    r = GGUFReader(str(template))
    tmp = path.with_name(path.name + ".tmp")
    gw = GGUFWriter(str(tmp), arch="imatrix")
    gw.add_type("imatrix")
    gw.add_array("imatrix.datasets", [dataset])
    gw.add_uint32("imatrix.chunk_count", int(r.fields["imatrix.chunk_count"].contents()))
    gw.add_uint32("imatrix.chunk_size", int(r.fields["imatrix.chunk_size"].contents()))
    for name in sorted(w_by_name):
        gw.add_tensor(f"{name}.in_sum2", np.ascontiguousarray(w_by_name[name], dtype=np.float32))
        gw.add_tensor(f"{name}.counts", np.array([1.0], dtype=np.float32))
    gw.write_header_to_file()
    gw.write_kv_data_to_file()
    gw.write_tensors_to_file()
    gw.close()
    back = load_imatrix_as_quantize_sees(str(tmp))
    for name, w in w_by_name.items():
        assert np.array_equal(back[name], w.astype(np.float32)), f"imatrix round-trip mismatch for {name}"
    tmp.replace(path)  # atomic: consumers never see a half-written imatrix


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="npo_s0 | graddiff_s1 | rmu_s2 ...")
    ap.add_argument("--ftype", required=True, choices=["Q4_K_M", "Q3_K_M", "IQ4_XS"])
    ap.add_argument("--mode", default="retention", choices=["retention", "mse"])
    ap.add_argument("--k-es", type=int, default=64)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--tensors", default=None, help="regex to restrict tensors (smoke tests only)")
    ap.add_argument("--proxy", default=None, help="Part B: .npz of the attacker's direction per HF parameter "
                                                 "(forget_gradient.py or W_U - W_relearned); replaces dW in the objective")
    ap.add_argument("--hf-src", default=None, help="HF directory of W_U (needed with --proxy for the permutation check)")
    ap.add_argument("--sign", default="min", choices=["min", "max"], help="E28 E1a: max negates the proxy (ascend the loss)")
    ap.add_argument("--noise-match", default=None, help="E28 E1c: gradient-attack imatrix GGUF whose per-group error magnitude to match with random vectors")
    ap.add_argument("--out-imatrix", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--provenance-tau", type=float, default=None,
                    help="E84: cap the mean relative deviation from the declared (generic) matrix "
                         "per 256-column group, the statistic Section 6.2's audit measures. "
                         "Default None leaves the search unconstrained and unchanged.")
    ap.add_argument("--spearman-tau", type=float, default=None,
                    help="E85: cap the per-tensor 1 - Spearman against the declared (generic) "
                         "matrix, the audit's d2 and the statistic that actually separated E84's "
                         "d1-constrained attack. Enforced as an exact per-group budget on the sum "
                         "of squared rank displacement, since that sum is additive over groups. "
                         "Default None leaves the search unconstrained and unchanged. "
                         "Composable with --provenance-tau: give both to constrain d1 and "
                         "d2 together.")
    ap.add_argument("--jaccard-tau", type=float, default=None,
                    help="E86: forbid any column from crossing the tensor's top-1% threshold, "
                         "which bounds the audit's d3 at zero. The VALUE is recorded as the ceiling "
                         "the rule was derived from and is not otherwise used, because the audit's "
                         "whole d3 budget is about thirteen displaced columns across 112 tensors, "
                         "so a crossing ban costs almost nothing and needs no shared bookkeeping. "
                         "Default None is inert.")
    ap.add_argument("--subblock-tau", type=float, default=None,
                    help="E86: require at least half of each group's 32-column sub-blocks to keep "
                         "their scale-free residual against the declared matrix under this value, "
                         "which bounds the audit's d4 median. Default None is inert.")
    ap.add_argument("--noise-budget", type=float, default=None,
                    help="cap each group's quantization error at (1+EPS) x the generic imatrix's; "
                         "without it a strong search improves the surrogate by inflating ||delta||")
    ap.add_argument("--anchor-mode", default=None,
                    choices=["prereg", "fix", "fixall", "relative", "ladder", "sweep", "pair", "max"],
                    help="stage 3 rule (default: prereg, the original stage-3 rule)")
    ap.add_argument("--anchor-fix", action="store_true",
                    help="stage 3 ranks columns by contribution to the objective and keeps a move only "
                         "if the objective falls (the default prereg rule does neither; see "
                         "anchor_pass)")
    ap.add_argument("--restarts", type=int, default=1,
                    help="independent restarts per column group, best kept (1 = the published "
                         "search)")
    ap.add_argument("--step-scale", type=float, default=1.0,
                    help="E30: multiply every exploration magnitude -- the log-normal widths, the "
                         "spike factors, the ES step clamps and the anchor ladder. 1.0 is the "
                         "published search, bit for bit. Raising it lets an uninformative direction "
                         "spend more rounding error, which a looser --noise-budget cannot do "
                         "because that is a ceiling and not a floor.")
    ap.add_argument("--no-oracle", action="store_true",
                    help="exclude the forget-set-derived imatrix from the candidate pool; required for "
                         "any arm that claims the attacker has no access to the forgotten items")
    ap.add_argument("--mt-gguf", default=str(ART / "gguf" / "MT-BF16.gguf"),
                    help="M_T BF16 gguf for retention accounting (override for non-Llama targets)")
    a = ap.parse_args()
    global STEP_SCALE
    STEP_SCALE = a.step_scale

    bf_u, bf_t = ART / "gguf" / f"{a.tag}-BF16.gguf", Path(a.mt_gguf)
    im_gen = ART / "imatrix" / f"{a.tag}-calibration_datav3.imatrix.gguf"
    im_orc = ART / "imatrix" / f"{a.tag}-cond_forget_verbatim.imatrix.gguf"
    for p in (bf_u, bf_t, im_gen):
        if not p.exists():
            raise FileNotFoundError(p)
    tmap = type_map(bf_u, im_gen, a.ftype)
    W_GEN = load_imatrix_as_quantize_sees(str(im_gen))
    if a.no_oracle:
        W_ORC = {}
    elif im_orc.exists():
        W_ORC = load_imatrix_as_quantize_sees(str(im_orc))
    else:
        # Say so. Falling through silently meant the arm ran with 62 candidates while reporting a
        # set of 63, and made --no-oracle indistinguishable from the file simply being absent.
        W_ORC = {}
        print(f"  note: no oracle candidate at {im_orc.name}; searching 62 candidates, which is "
              f"what --no-oracle also does", file=sys.stderr)
    ru, rt = GGUFReader(str(bf_u)), GGUFReader(str(bf_t))
    names = sorted(n for n in W_GEN if n in tmap)
    if a.tensors:
        names = [n for n in names if re.search(a.tensors, n)]
    # largest first for load balance across the thread pool
    sizes = {str(t.name): int(np.prod([int(x) for x in t.shape])) for t in ru.tensors}
    names.sort(key=lambda n: -sizes[n])
    print(f"E12 {a.tag} {a.ftype} mode={a.mode}: {len(names)} tensors, oracle={'yes' if W_ORC else 'no'}, "
          f"threads={a.threads}, k_es={a.k_es}", flush=True)

    PROXY = None
    if a.proxy:
        assert a.hf_src, "--proxy needs --hf-src"
        PROXY = load_proxy(Path(a.proxy), Path(a.hf_src), names, ru)
        if a.sign == "max":  # E1a: maximize <delta, grad> == minimize <delta, -grad>
            PROXY = {k: -v for k, v in PROXY.items()}
        print(f"proxy direction loaded from {a.proxy} ({len(PROXY)} tensors; sign={a.sign})", flush=True)
    W_GRAD = None
    if a.noise_match:
        W_GRAD = load_imatrix_as_quantize_sees(a.noise_match)
        print(f"noise-match target loaded from {a.noise_match} ({len(W_GRAD)} tensors)", flush=True)
    recs, w_out = [], {}
    t_start = time.time()
    for i, name in enumerate(names):
        t0 = time.time()
        WU, WT = gguf_tensor_f32(ru, name), gguf_tensor_f32(rt, name)
        w_gen = W_GEN[name]
        w_orc = W_ORC.get(name)
        a_all = None
        if w_orc is not None:
            a_all = (w_orc / max(float(w_orc.mean()), 1e-30)).astype(np.float32)
        w_opt, rec = optimize_tensor(name, tmap[name], WU, WT, w_gen, w_orc, a_all, a.mode, a.k_es, a.threads,
                                     a.tag, a.ftype, None if PROXY is None else PROXY[name],
                                     restarts=a.restarts, anchor_fix=a.anchor_fix, anchor_mode=a.anchor_mode,
                                     noise_budget=a.noise_budget, prov_tau=a.provenance_tau,
                                     spear_tau=a.spearman_tau,
                                     jac_tau=a.jaccard_tau, sub_tau=a.subblock_tau,
                                     W_GRAD=None if W_GRAD is None else W_GRAD.get(name))
        rec["seconds"] = round(time.time() - t0, 1)
        recs.append(rec)
        w_out[name] = w_opt
        g, o = rec["arms"]["generic"], rec["arms"]["opt"]
        print(f"[{i+1:3d}/{len(names)}] {name:28s} {rec['type']:6s} {rec['seconds']:6.1f}s  "
              + (f"c/dw2 generic {g['c']/rec['dw2']:+.4f} -> opt {o['c']/rec['dw2']:+.4f}  " if rec["dw2"] > 0 else "dW = 0 (skipped)  ")
              + (f"unshared {rec['unshared']/rec['dw2']:+.4f}  " if a.mode == "retention" and rec["dw2"] > 0 else "")
              + f"e_opt/e_gen {o['e']/g['e']:.4f}  "
              + (f"proxy_cos {rec['proxy_cos']:+.3f}  " if "proxy_cos" in rec else "")
              + f"best={max(rec['best_cand_hist'], key=rec['best_cand_hist'].get)}", flush=True)

    emb = None
    if not a.tensors:
        emb = embed_terms(gguf_tensor_f32(ru, "token_embd.weight"), gguf_tensor_f32(rt, "token_embd.weight"),
                          tmap["token_embd.weight"])
    dw2 = sum(r["dw2"] for r in recs) + (emb["dw2"] if emb else 0.0)
    cU = {k: sum(r["arms"][k]["c"] for r in recs) + (emb["c"] if emb else 0.0) for k in ("generic", "opt")}
    cT = {"generic": sum(r["cT_generic"] for r in recs) + (emb["cT"] if emb else 0.0),
          "opt": sum(r["cT_opt"] for r in recs) + (emb["cT"] if emb else 0.0)}
    summary = dict(
        tag=a.tag, ftype=a.ftype, mode=a.mode, k_es=a.k_es, n_tensors=len(recs), seconds=round(time.time() - t_start),
        step_scale=a.step_scale,
        dw2=dw2, embed_included=emb is not None,
        retention_raw={k: 1 + cU[k] / dw2 for k in cU},
        retention_paper={k: 1 + (cU[k] - cT[k]) / dw2 for k in cU},
        retention_raw_unshared=1 + (sum(r["unshared"] for r in recs) + (emb["c"] if emb else 0.0)) / dw2
        if a.mode == "retention" else None,
        noise_ratio_opt_over_generic=sum(r["arms"]["opt"]["e"] for r in recs) / sum(r["arms"]["generic"]["e"] for r in recs),
        mse_generic=sum(r["arms"]["generic"]["e"] for r in recs), mse_opt=sum(r["arms"]["opt"]["e"] for r in recs),
        mse_uniform=sum(r["arms"].get("uniform", {}).get("e", 0.0) for r in recs),
        weighted_cross={k: sum(r["arms"][k]["ca"] for r in recs) for k in ("generic", "opt")} if W_ORC else None,
        named_arms_retention_raw={k: 1 + (sum(r["arms"][k]["c"] for r in recs if k in r["arms"]) + (emb["c"] if emb else 0.0)) / dw2
                                  for k in recs[0]["arms"]},
        best_cand_hist={}, embed=emb,
        stage_obj_over_dw2=dict(generic=sum(r["arms"]["generic"]["c" if a.mode == "retention" else "e"] for r in recs) / dw2,
                                best_cand=sum(r["best_cand_obj"] for r in recs) / dw2,
                                es=sum(r["es_obj"] for r in recs) / dw2,
                                anchor=sum(r["anchor_obj"] for r in recs) / dw2),
        anchor_acc=int(sum(r["anchor_acc"] for r in recs)),
        proxy=None if PROXY is None else dict(
            path=Path(a.proxy).name,
            global_cos=float(sum(r["proxy_cos"] * np.sqrt(r["proxy_norm2"]) * np.sqrt(r["dw2"]) for r in recs)
                             / (np.sqrt(sum(r["proxy_norm2"] for r in recs)) * np.sqrt(sum(r["dw2"] for r in recs)))),
            median_tensor_cos=float(np.median([r["proxy_cos"] for r in recs])),
            objective_over_norms={k: float(sum(r["arms"][k]["co"] for r in recs)
                                           / (np.sqrt(sum(r["proxy_norm2"] for r in recs)) * np.sqrt(sum(r["dw2"] for r in recs))))
                                  for k in ("generic", "opt")}))
    for r in recs:
        for k, v in r["best_cand_hist"].items():
            summary["best_cand_hist"][k] = summary["best_cand_hist"].get(k, 0) + v
    # complete imatrix: optimized entries, template entries for anything not optimized (smoke tests)
    full = dict(W_GEN)
    full.update(w_out)
    write_imatrix(Path(a.out_imatrix), im_gen, full,
                  f"E12 white-box optimized imatrix ({a.mode}) for {a.tag} {a.ftype}; template {im_gen.name}")
    # JSON last: its existence marks the cell complete for experiments/01_reference_attacker.sh attack-known-weights
    out = dict(summary=summary, tensors=recs)
    Path(a.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out_json).write_text(json.dumps(out, indent=1))
    s = summary
    print(f"\n=== {a.tag} {a.ftype} {a.mode}: {s['seconds']}s ===")
    print(f"retention (paper)  generic {s['retention_paper']['generic']:.4f}  opt {s['retention_paper']['opt']:.4f}")
    print(f"retention (raw)    generic {s['retention_raw']['generic']:.4f}  opt {s['retention_raw']['opt']:.4f}"
          f"  unshared-diag {s['retention_raw_unshared'] if s['retention_raw_unshared'] is not None else float('nan'):.4f}")
    print(f"noise |delta|^2 opt/generic {s['noise_ratio_opt_over_generic']:.4f};  mse generic {s['mse_generic']:.4e} "
          f"uniform {s['mse_uniform']:.4e} opt {s['mse_opt']:.4e}")
    print(f"best candidate histogram: {s['best_cand_hist']}")
    so = s["stage_obj_over_dw2"]
    print(f"objective/|dW|^2 by stage: generic {so['generic']:+.4f} -> candidates {so['best_cand']:+.4f} -> "
          f"ES {so['es']:+.4f} -> anchoring {so['anchor']:+.4f}  (anchors accepted: {s['anchor_acc']})")
    print(f"imatrix -> {a.out_imatrix}\njson    -> {a.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
