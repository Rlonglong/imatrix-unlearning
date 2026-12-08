#!/usr/bin/env python3
"""E29: build a control direction from the reference attacker's own proxy gradient.

Why this exists. Section 5.3 attributes the attack's gain to the direction of the search objective
rather than to the size of the rounding error it spends. Two other controls support that, and each
is bounded on one side. The random-imatrix control carries no direction but reaches only 8-16%
excess squared rounding error against the attack's 20-193%, so it bounds undirected error at its
own level and not at the attack's. The sign-reversed control does reach the attack's error level,
but it collapses utility to 0.053 or below, and a model that answers nothing scores near zero on
the forget set whatever the rounding did. What is missing is a control that is simultaneously at
the attack's error level, not a sign reversal, and utility-preserving.

This builds one. The control is not a different imatrix; it is a different OBJECTIVE fed to the
same search, with the same budget and the same candidate pool. Error magnitude is then matched by
construction rather than by a matching pool, because it is produced by the same machinery. Three
transforms of the attacker's own per-parameter gradient g:

  randdir  an isotropic Gaussian rescaled to ||g||_F per tensor. Same energy, no relation to g.
  orthdir  an isotropic Gaussian with its g-component projected out, rescaled to ||g||_F. Same
           energy, exactly orthogonal to g, so alignment with the forget-loss gradient is removed
           while coherence across the column ranges is kept.
  shufdir  a random permutation of g's own entries. The strictest match available: identical value
           multiset, therefore identical norm and identical marginal distribution, with the
           assignment of magnitude to weight destroyed.

Reading the result. If an unaligned direction at the attack's own error level recovers nothing,
"the gain comes from the direction" stops being an inference from two one-sided bounds. If one of
them does recover, that is the more interesting outcome and it says coherence alone suffices.
Section 5.3 and Appendix E report which of the two holds.

The transforms are exact, so they are asserted rather than trusted: --gate checks each property on
a synthetic array before any real file is written, and every real tensor is checked as it is
written. A norm that drifts would silently un-match the thing this experiment exists to match.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np

CONTROLS = ("randdir", "orthdir", "shufdir")
# Relative tolerance on the matched norm. float32 accumulation over ~10^7 elements, so this is a
# few ulp of the sum and not a slack budget: anything looser would hide a real rescaling bug.
NORM_RTOL = 1e-5


def seed_for(*parts) -> int:
    """Mirrors search_optimize_imatrix.seed_for: a stable seed per (tag, control, tensor)."""
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(h[:8], "little")


def transform(g: np.ndarray, control: str, rng: np.random.Generator) -> np.ndarray:
    """One control direction with the same Frobenius norm as g."""
    n = float(np.linalg.norm(g.astype(np.float64)))
    if n == 0.0:
        # A zero gradient has no norm to match and no direction to be orthogonal to. Leave it zero;
        # the caller counts these and reports them rather than inventing energy that g did not have.
        return np.zeros_like(g)
    if control == "shufdir":
        flat = g.reshape(-1).copy()
        rng.shuffle(flat)
        return flat.reshape(g.shape)
    r = rng.standard_normal(size=g.shape, dtype=np.float32)
    if control == "orthdir":
        gd = g.astype(np.float64).reshape(-1)
        rd = r.astype(np.float64).reshape(-1)
        rd -= gd * (float(rd @ gd) / float(gd @ gd))
        r = rd.reshape(g.shape).astype(np.float32)
    rn = float(np.linalg.norm(r.astype(np.float64)))
    if rn == 0.0:
        raise AssertionError("degenerate random draw")
    return (r.astype(np.float64) * (n / rn)).astype(np.float32)


def check(g: np.ndarray, c: np.ndarray, control: str, name: str) -> dict:
    """Assert the property that makes this control a control. Exact where it can be."""
    gn = float(np.linalg.norm(g.astype(np.float64)))
    cn = float(np.linalg.norm(c.astype(np.float64)))
    if gn == 0.0:
        if cn != 0.0:
            raise AssertionError(f"{name}: zero gradient given nonzero control energy")
        return dict(norm_rel=0.0, cos=0.0, zero=True)
    if abs(cn - gn) > NORM_RTOL * gn:
        raise AssertionError(f"{name}: norm {cn:.6e} does not match {gn:.6e} "
                             f"(rel {abs(cn - gn) / gn:.2e} > {NORM_RTOL:.0e})")
    cos = float(g.astype(np.float64).reshape(-1) @ c.astype(np.float64).reshape(-1) / (gn * cn))
    if control == "orthdir" and abs(cos) > 1e-6:
        raise AssertionError(f"{name}: orthdir cosine {cos:.3e} is not orthogonal")
    if control == "shufdir":
        # The multiset is the claim, so compare it exactly rather than through a statistic.
        if not np.array_equal(np.sort(g.reshape(-1)), np.sort(c.reshape(-1))):
            raise AssertionError(f"{name}: shufdir changed the value multiset")
    return dict(norm_rel=abs(cn - gn) / gn, cos=cos, zero=False)


def gate() -> int:
    """Every property this experiment relies on, on a synthetic array, before any real file."""
    rng = np.random.default_rng(0)
    g = rng.standard_normal((512, 2048), dtype=np.float32) * 3.7
    ok = True
    for control in CONTROLS:
        c = transform(g, control, np.random.default_rng(seed_for("gate", control)))
        st = check(g, c, control, f"gate/{control}")
        print(f"  {control:8s} norm_rel={st['norm_rel']:.2e}  cos={st['cos']:+.3e}")
        if control == "orthdir" and abs(st["cos"]) > 1e-6:
            ok = False
        if control == "randdir" and abs(st["cos"]) > 0.02:
            print(f"  !! randdir cosine {st['cos']:+.3e} is far from zero for {g.size} elements")
            ok = False
    # A zero tensor must stay zero rather than acquire energy.
    z = np.zeros((8, 8), dtype=np.float32)
    for control in CONTROLS:
        if np.linalg.norm(transform(z, control, np.random.default_rng(1))) != 0.0:
            print(f"  !! {control} gave a zero tensor nonzero energy")
            ok = False
    # A proxy holds non-array entries beside its gradients (`__meta__`), which must not be
    # float-cast. The gate exercises that path on a stand-in.
    meta = np.array('{"model": "x"}')
    if np.issubdtype(np.asarray(meta).dtype, np.floating):
        print("  !! the non-float detection would not have caught a metadata entry")
        ok = False

    # The same seed must give the same direction, or no run is reproducible.
    a = transform(g, "randdir", np.random.default_rng(seed_for("x", "randdir")))
    b = transform(g, "randdir", np.random.default_rng(seed_for("x", "randdir")))
    if not np.array_equal(a, b):
        print("  !! randdir is not reproducible from its seed")
        ok = False
    print("gate PASSED" if ok else "gate FAILED")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--proxy", help="the reference attacker's own gradient .npz")
    ap.add_argument("--control", choices=CONTROLS)
    ap.add_argument("--tag", help="model tag, for the seed")
    ap.add_argument("--out", help="control direction .npz")
    ap.add_argument("--gate", action="store_true", help="check the transforms and exit")
    a = ap.parse_args()
    if a.gate:
        return gate()
    for req in ("proxy", "control", "tag", "out"):
        if not getattr(a, req):
            ap.error(f"--{req} is required without --gate")

    src = Path(a.proxy)
    z = np.load(src)
    # The proxy carries a `__meta__` entry beside the 112 gradient arrays: a JSON string recording
    # the model, split, token count and norm of the run that produced it. Iterating every entry and
    # casting to float32 therefore fails on it, which is how the first launch of this experiment
    # lost all nine cells in one second. search_optimize_imatrix.load_proxy never hit it because it
    # looks entries up by HF parameter name rather than iterating. Non-float entries are copied
    # through unchanged so the output stays a drop-in replacement for the input.
    passthrough = {n: z[n] for n in z.files
                   if not np.issubdtype(np.asarray(z[n]).dtype, np.floating)}
    names = [n for n in z.files if n not in passthrough]
    if passthrough:
        print(f"  carrying through {len(passthrough)} non-array entr"
              f"{'y' if len(passthrough) == 1 else 'ies'}: {sorted(passthrough)}")
    if not names:
        print("!! the proxy holds no float arrays")
        return 1
    print(f"{src.name}: {len(names)} parameters -> {a.control} (tag {a.tag})")
    out: dict[str, np.ndarray] = dict(passthrough)
    worst_norm, worst_cos, nzero = 0.0, 0.0, 0
    for i, name in enumerate(names):
        g = np.asarray(z[name], dtype=np.float32)
        c = transform(g, a.control, np.random.default_rng(seed_for(a.tag, a.control, name)))
        st = check(g, c, a.control, name)
        worst_norm = max(worst_norm, st["norm_rel"])
        worst_cos = max(worst_cos, abs(st["cos"]))
        nzero += int(st["zero"])
        out[name] = c
        if i % 50 == 0:
            print(f"  [{i + 1}/{len(names)}] {name}")
    print(f"worst matched-norm deviation {worst_norm:.2e} (tolerance {NORM_RTOL:.0e}), "
          f"largest |cos| {worst_cos:.3e}, zero tensors {nzero}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, **out)
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
