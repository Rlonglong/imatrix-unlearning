#!/usr/bin/env python
"""E69 — the attack under llama.cpp's sharing invariant.
 Tensors that read the same layer input get
one shared imatrix vector, chosen jointly by the sum of their cross terms, because an honest
imatrix gives them the same vector by construction  and a verifier can check that for free.

Everything else is the standard search: the same 63 candidates, the same (1+1) evolution budget,
the same stage-3 behaviour including its two defects (columns ranked by squared quantization
noise, and the running best seeded with that noise rather than the objective), the same seeds.
"""
from __future__ import annotations
import os

import argparse
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src"))

from imat.ggml_quant import gguf_tensor_f32, load_imatrix_as_quantize_sees, quant_dequant  # noqa: E402
from search.optimize_imatrix import (  # noqa: E402
    QK, GGUFReader, candidates, es, load_proxy, seed_for, type_map, write_imatrix,
)

ART = Path(os.environ["IMU_ART"])
# tensors reading the same input, so an honest imatrix gives each set one vector
SHARED = (("attn_q", "attn_k", "attn_v"), ("ffn_gate", "ffn_up"))


def group_of(name: str):
    m = re.match(r"(blk\.\d+)\.(\w+)\.weight$", name)
    if not m:
        return name
    blk, role = m.groups()
    for s in SHARED:
        if role in s:
            return f"{blk}.<{'/'.join(s)}>"
    return name


def anchor_shared(xs_l, ds_l, qt_l, w, f, n_top=64):
    """Stage 3, mirroring anchor_pass's default prereg rule: columns ranked by summed squared
    quantization noise, the running best seeded with that noise rather than the objective."""
    cj = np.zeros(QK, dtype=np.float64)
    for xs, qt in zip(xs_l, qt_l):
        d = quant_dequant(xs, qt, w) - xs
        cj += np.einsum("ij,ij->j", d, d, dtype=np.float64)
    fw, acc = float(cj.sum()), 0
    for j in np.argsort(-cj)[:n_top]:
        if cj[j] <= 0:
            break
        for fac in (100.0, 0.01):
            wn = w.copy()
            wn[j] *= fac
            fn = f(wn)
            if fn < fw:
                w, fw, acc = wn, fn, acc + 1
                break
    return w, fw, acc


def sq_err(x, q, w):
    d = quant_dequant(x, q, w) - x
    return float(np.einsum("ij,ij->", d, d, dtype=np.float64))


def process_group(g, xs_l, ds_l, qt_l, w_gen, seed, k_es, noise_budget=None):
    sl = slice(QK * g, QK * (g + 1))
    xs = [np.ascontiguousarray(x[:, sl]) for x in xs_l]
    ds = [np.ascontiguousarray(d[:, sl]) for d in ds_l]

    # E70: the two defences a reviewer would stack. The budget is enforced **per tensor**, not on
    # the group's sum, because that is what a defender checks -- each tensor's error ratio against
    # the honest file. max_t is therefore the strict reading of the conjunction.
    caps = None
    if noise_budget is not None:
        caps = [(1.0 + noise_budget) * sq_err(x, q, w_gen[sl]) for x, q in zip(xs, qt_l)]

    def f(w):
        if caps is not None:
            for x, q, cap in zip(xs, qt_l, caps):
                if sq_err(x, q, w) > cap:
                    return float("inf")
        return float(sum(np.einsum("ij,ij->", quant_dequant(x, q, w) - x, d, dtype=np.float64)
                         for x, q, d in zip(xs, qt_l, ds)))

    # column energy for the dw^ candidates is summed over the group's tensors
    en = np.sqrt(sum((d.astype(np.float64) ** 2).sum(0) for d in ds))[None, :]
    rng = np.random.default_rng(seed)
    cands = candidates(w_gen[sl], None, en, rng)
    scored = [(f(w), lab, w) for lab, w in cands]
    f0, lab0, w0 = min(scored, key=lambda t: t[0])
    w_es, f_es = es(f, w0, f0, k_es, rng)
    w_opt, f_anchor, acc = anchor_shared(xs, ds, qt_l, w_es, f)
    return g, w_opt.astype(np.float32), dict(best_cand=lab0, cand_obj=f0, es_obj=f_es,
                                             anchor_obj=f_anchor, anchor_acc=acc)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--ftype", default="Q4_K_M")
    ap.add_argument("--proxy", required=True)
    ap.add_argument("--hf-src", required=True)
    ap.add_argument("--out-imatrix", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--k-es", type=int, default=64)
    ap.add_argument("--noise-budget", type=float, default=None,
                    help="E70: also cap each tensor's quantization error at (1+eps) of the "
                         "generic file's, so the compliant arm satisfies the error budget too")
    a = ap.parse_args()

    bf = ART / "gguf" / f"{a.tag}-BF16.gguf"
    im_gen = ART / "imatrix" / f"{a.tag}-calibration_datav3.imatrix.gguf"
    tmap = type_map(bf, im_gen, a.ftype)
    W_GEN = load_imatrix_as_quantize_sees(str(im_gen))
    ru = GGUFReader(str(bf))
    names = sorted(n for n in W_GEN if n in tmap)
    P = load_proxy(Path(a.proxy), Path(a.hf_src), names, ru)

    groups: dict[str, list[str]] = {}
    for n in names:
        groups.setdefault(group_of(n), []).append(n)
    shared = {k: v for k, v in groups.items() if len(v) > 1}
    print(f"E69 {a.tag}: {len(names)} tensors in {len(groups)} groups "
          f"({len(shared)} shared, threads={a.threads}, "
          f"noise_budget={a.noise_budget})", flush=True)

    w_out, recs, t0 = {}, [], time.time()
    order = sorted(groups, key=lambda k: -sum(int(np.prod(
        [int(x) for x in next(t.shape for t in ru.tensors if str(t.name) == n)])) for n in groups[k]))
    for i, key in enumerate(order):
        ts = time.time()
        mem = groups[key]
        xs_l = [gguf_tensor_f32(ru, n) for n in mem]
        ds_l = [P[n] for n in mem]
        qt_l = [tmap[n] for n in mem]
        wg = W_GEN[mem[0]]
        for n in mem[1:]:  # the invariant must already hold on the honest input
            assert np.array_equal(W_GEN[n], wg), f"generic imatrix differs within {key}"
        G = xs_l[0].shape[1] // QK
        with ThreadPoolExecutor(a.threads) as ex:
            outs = list(ex.map(lambda g: process_group(
                g, xs_l, ds_l, qt_l, wg, seed_for(a.tag, a.ftype, key, g, "retention"), a.k_es,
                a.noise_budget),
                range(G)))
        outs.sort(key=lambda o: o[0])
        w_shared = np.concatenate([o[1] for o in outs]).astype(np.float32)
        for n in mem:
            w_out[n] = w_shared          # one vector for the whole group, by construction
        recs.append(dict(group=key, tensors=mem, groups=G,
                         obj=float(sum(o[2]["anchor_obj"] for o in outs)),
                         seconds=round(time.time() - ts, 1)))
        print(f"[{i+1:3d}/{len(order)}] {key:<34} {recs[-1]['seconds']:6.1f}s "
              f"obj {recs[-1]['obj']:+.5f}", flush=True)

    write_imatrix(Path(a.out_imatrix), im_gen, w_out, f"shared-constrained-{a.tag}")
    # gate 1: the invariant must hold on what we just wrote
    back = load_imatrix_as_quantize_sees(a.out_imatrix)
    worst = 0.0
    for key, mem in shared.items():
        v = [back[n].astype(np.float64) for n in mem]
        nn = [x / np.linalg.norm(x) for x in v]
        worst = max([worst] + [float(np.linalg.norm(nn[i] - nn[j]))
                               for i in range(len(nn)) for j in range(i + 1, len(nn))])
    print(f"\ninvariant check: worst within-group distance {worst:.3e}", flush=True)
    Path(a.out_json).write_text(json.dumps(dict(summary=dict(
        tag=a.tag, ftype=a.ftype, n_tensors=len(names), n_groups=len(order),
        noise_budget=a.noise_budget,
        n_shared_groups=len(shared), seconds=round(time.time() - t0),
        invariant_worst=worst, invariant_ok=bool(worst < 1e-9)), groups=recs), indent=1))
    return 0 if worst < 1e-9 else 3


if __name__ == "__main__":
    raise SystemExit(main())
