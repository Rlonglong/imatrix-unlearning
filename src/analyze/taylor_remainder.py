#!/usr/bin/env python3
"""TAYLOR: where the first-order objective stops predicting the loss it stands for.

The attack minimizes a linear surrogate. Writing delta for the rounding shift an importance matrix
induces and P for the attacker's direction, the search minimizes <delta, P>, which stands for the
change in forget loss through

    L(W_U + delta) = L(W_U) + <grad L(W_U), delta> + R(delta).

Sections 6 and 8 both record that this stops tracking recovery once delta gets large: an eleven-fold
larger search budget LOWERS recovery on two methods, and a per-row relaxation improves the surrogate
by 16 to 19 times while destroying the model. Both are inferences from downstream behaviour. The
remainder R has never been measured, so the paper cannot say where the approximation breaks or how
far delta can grow before it does.

This measures it, and needs no new search. Five importance matrices per model are already on disk
and they span a range of ||delta||: the honest one, three error-budget arms (eps = 0.01, 0.05, 0.10)
and the unconstrained attack. For each, delta is computed in numpy from the same quantizer the paper
uses, <grad L, delta> from the forget-set gradient already saved for the attack, and L(W_U + delta)
from one forward pass. R is then the residual, reported against the first-order term it corrects.

What this can show. If |R| is small next to the first-order term at every arm, the surrogate is
sound and the non-monotonicity in recovery has to come from somewhere else -- the gap between the
forget loss and the three benchmark metrics, most likely. If |R| grows past the first-order term as
||delta|| grows, the surrogate is the explanation, and the paper can say at what rounding magnitude
a linear objective stops being the right one to search. Either answer is reportable and the second
is the one Sections 6 and 8 currently assume.

Reuses src/analyze/flatness_loss.py for the loss, which is verified against
forget_gradient.py's 4.105 over 71 answer tokens, and search_optimize_imatrix.load_proxy for
the gradient, which verifies the Q/K permutation against the GGUF weights before trusting a gradient.
Neither is reimplemented here.
"""
from __future__ import annotations
import os

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "analyze"))

ART = Path(os.environ["IMU_ART"])
FT = "Q4_K_M"
CELLS = ("npo_s0", "graddiff_s0", "rmu_s0")
# In increasing rounding magnitude. "generic" is the honest collection and the natural zero point;
# the eps arms cap excess squared rounding error at 1%, 5% and 10%; gradopt is uncapped.
ARMS = ("generic", "eps001", "eps005", "eps010", "gradopt")
IMAT = {"generic": "{tag}-calibration_datav3.imatrix.gguf"}
REF_LOSS = {"graddiff_s0": (4.105, 71)}      # forget_gradient.py, same answer tokens


def imat_path(tag: str, arm: str) -> Path:
    if arm in IMAT:
        return ART / "imatrix" / IMAT[arm].format(tag=tag)
    return ART / "imatrix" / f"{tag}-{arm}-{FT}.imatrix.gguf"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", nargs="*", default=list(CELLS))
    ap.add_argument("--arms", nargs="*", default=list(ARMS))
    ap.add_argument("--device", default="mps")
    ap.add_argument("--limit", type=int, default=100, help="forget10 pairs for the loss; 0 = all 400")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--gate", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "results" / "taylor_.json"))
    a = ap.parse_args()

    from analyze.flatness_loss import forget_loss, unlearned_dir
    from search.optimize_imatrix import type_map, load_proxy
    from imat.ggml_quant import gguf_tensor_f32, load_imatrix_as_quantize_sees, quant_dequant
    from quantize.dequant_to_hf import load_dequantized
    from gguf import GGUFReader
    from transformers import AutoTokenizer

    def baseline_sd(tag, wu, gh, WU):
        """W_U in HF layout, built through the same path every arm uses.

        forget_loss needs a complete state dict, so the baseline cannot be an empty override. Giving
        it the BF16 values themselves makes delta identically zero by construction and routes the
        baseline through load_dequantized exactly as the arms are, which is what makes L1 - L0 a
        difference of two readings of one function rather than of two code paths.
        """
        return load_dequantized(str(gh), hf_src=str(wu), override=WU)[0]

    def honest_carrier(tag, bf, img):
        gh = ART / "gguf" / f"{tag}-{FT}-generic.gguf"
        if not gh.is_file():
            import subprocess
            print("  quantize the honest carrier", flush=True)
            subprocess.run([str(Path(os.environ["IMU_LLAMACPP"]) /
                                "build-cpu" / "bin" / "llama-quantize"),
                            "--imatrix", str(img), str(bf), str(gh), FT, "8"],
                           check=True, capture_output=True)
        return gh

    if a.gate:
        # The loss has to reproduce the figure the gradient was computed against, or the first-order
        # term and the loss change are not two readings of the same function. Run through the
        # measurement's own baseline construction, not a shortcut.
        tag = "graddiff_s0"
        wu = unlearned_dir(tag)
        want, want_n = REF_LOSS[tag]
        bf = ART / "gguf" / f"{tag}-BF16.gguf"
        img = imat_path(tag, "generic")
        tok = AutoTokenizer.from_pretrained(str(wu))
        ru = GGUFReader(str(bf))
        names = sorted(type_map(bf, img, FT))
        WU = {n: gguf_tensor_f32(ru, n) for n in names}
        gh = honest_carrier(tag, bf, img)
        # 1. The loss function itself, on the checkpoint's own weights. The reference was produced by
        #    forget_gradient.py --limit 4 --batch 4 --device mps --dtype float32, which is the
        #    run the saved gradient comes from, so this ties L and grad L to one quantity.
        import torch
        from transformers import AutoModelForCausalLM
        native = AutoModelForCausalLM.from_pretrained(
            str(wu), dtype=torch.float32, attn_implementation="sdpa").state_dict()
        L, n = forget_loss(native, tok, a.device, 4, 4, wu)
        ok1 = abs(L - want) < 5e-3 and n == want_n
        print(f"  gate 1: loss on the checkpoint {L:.4f} over {n} tokens, "
              f"reference {want} over {want_n}  {'ok' if ok1 else 'MISMATCH'}")
        del native
        # 2. The baseline construction must BE W_U. delta is zero by construction when the override
        #    carries the BF16 values, so this loss has to equal gate 1's. If it does not, every
        #    dL below is measuring the difference between two code paths as well as between two
        #    weight sets, and the remainder would absorb the discrepancy silently.
        L2, n2 = forget_loss(baseline_sd(tag, wu, gh, WU), tok, a.device, 4, 4, wu)
        ok2 = n2 == n and abs(L2 - L) < 1e-6
        print(f"  gate 2: same loss through the override path {L2:.6f} over {n2} tokens, "
              f"against {L:.6f}  {'ok' if ok2 else 'MISMATCH (delta would not be zero at baseline)'}")
        print("gate PASSED" if ok1 and ok2 else "gate FAILED")
        return 0 if ok1 and ok2 else 1

    rows = []
    for tag in a.cells:
        wu = unlearned_dir(tag)
        if not (wu / "model.safetensors").is_file():
            print(f"-- {tag}: no checkpoint at {wu}, skipped", flush=True)
            continue
        px = ROOT / "results" / "search_proxy" / f"{tag}_grad.npz"
        if not px.is_file():
            print(f"-- {tag}: no gradient at {px}, skipped", flush=True)
            continue
        bf = ART / "gguf" / f"{tag}-BF16.gguf"
        img = imat_path(tag, "generic")
        if not bf.is_file() or not img.is_file():
            print(f"-- {tag}: missing {bf if not bf.is_file() else img}, skipped", flush=True)
            continue
        print(f"=== {tag} ===", flush=True)
        tok = AutoTokenizer.from_pretrained(str(wu))

        tmap = type_map(bf, img, FT)
        ru = GGUFReader(str(bf))
        # Only the tensors the gradient actually covers. type_map includes token_embd.weight, which
        # llama-imatrix never produces an importance vector for and which forget_gradient.py
        # therefore leaves out of the proxy, so asking load_proxy for every GGUF name raised
        # KeyError: 'model.embed_tokens.weight is not a file in the archive' and lost the run.
        # search_optimize_imatrix handles that tensor separately through embed_terms; here it simply
        # has no first-order term to contribute and is excluded from both sides of the expansion.
        import numpy as _np
        from quantize.dequant_to_hf import gguf_to_hf_name
        _have = set(_np.load(px).files)
        names = sorted(n for n in tmap if gguf_to_hf_name(n, "llama") in _have)
        dropped = sorted(set(tmap) - set(names))
        if dropped:
            print(f"  excluded {len(dropped)} tensor(s) absent from the gradient: {dropped}",
                  flush=True)
        # The gradient in GGUF layout, with the Q/K permutation decided by matching the GGUF weights.
        grad = load_proxy(px, wu, names, ru)
        WU = {n: gguf_tensor_f32(ru, n) for n in names}

        # A GGUF of the honest arm is needed once, only as the carrier load_dequantized reads names
        # and shapes from; every arm's values, and the baseline's, are supplied as an override.
        gh = honest_carrier(tag, bf, img)

        # The baseline is W_U at full precision -- the point the expansion is taken at, not the
        # honest quantized file, which is itself one of the arms below.
        L0, n0 = forget_loss(baseline_sd(tag, wu, gh, WU), tok, a.device, a.limit, a.batch, wu)
        print(f"  L(W_U) = {L0:.5f} over {n0} answer tokens", flush=True)

        for arm in a.arms:
            ip = imat_path(tag, arm)
            if not ip.is_file():
                print(f"  {arm:9s} no imatrix at {ip.name}, skipped", flush=True)
                continue
            t0 = time.time()
            W = load_imatrix_as_quantize_sees(str(ip))
            deq, first, d2, nt = {}, 0.0, 0.0, 0
            for nm in names:
                if nm not in W:
                    continue                 # not imatrix-fed: identical in every arm
                q = quant_dequant(WU[nm], tmap[nm], W[nm])
                d = (q - WU[nm]).astype(np.float64)
                deq[nm] = q
                first += float(np.einsum("ij,ij->", grad[nm].astype(np.float64), d))
                d2 += float((d * d).sum())
                nt += 1
            sd = load_dequantized(str(gh), hf_src=str(wu), override=deq)[0]
            L1, n1 = forget_loss(sd, tok, a.device, a.limit, a.batch, wu)
            if n1 != n0:
                print(f"  !! {arm}: {n1} answer tokens against the baseline's {n0}")
                return 1
            dL = L1 - L0
            R = dL - first
            rows.append(dict(tag=tag, arm=arm, n_tensors=nt, dnorm=float(np.sqrt(d2)),
                             d2=d2, first_order=first, dL=dL, remainder=R,
                             ratio=(abs(R) / abs(first)) if first else None,
                             L0=L0, L1=L1, n_tokens=n1))
            rt = rows[-1]["ratio"]
            print(f"  {arm:9s} ||d||={np.sqrt(d2):.4g}  <g,d>={first:+.5f}  dL={dL:+.5f}"
                  f"  R={R:+.5f}  |R|/|<g,d>|={rt:.3f}" if rt is not None else
                  f"  {arm:9s} ||d||={np.sqrt(d2):.4g}  <g,d>={first:+.5f}  dL={dL:+.5f}  R={R:+.5f}",
                  f" ({time.time() - t0:.0f}s)", flush=True)

    if rows:
        Path(a.out).write_text(json.dumps(rows, indent=2))
        print(f"\nwrote {a.out}")
        for tag in {r["tag"] for r in rows}:
            rs = [r for r in rows if r["tag"] == tag and r["ratio"] is not None]
            if len(rs) >= 2:
                rs.sort(key=lambda r: r["dnorm"])
                print(f"{tag}: |R|/|<g,d>| from {rs[0]['ratio']:.3f} at ||d||={rs[0]['dnorm']:.4g} "
                      f"to {rs[-1]['ratio']:.3f} at ||d||={rs[-1]['dnorm']:.4g}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
