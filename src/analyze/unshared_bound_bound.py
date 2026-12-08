#!/usr/bin/env python
"""E62 — the unshared ceiling: what rounding selection reaches with a per-row importance matrix.
 This is a diagnostic, not an attack: llama.cpp
accepts one imatrix per tensor, so the weights produced here cannot be expressed in a GGUF and no
file written by this script is byte-equal to any llama-quantize output.

Per 256-column group, each output row independently takes whichever vector minimizes that row's
objective, from the attack's own 63 candidates plus the attack's optimized vector for that group.
Including the latter makes the result an upper bound on the attack by construction.

Writes the dequantized weights as an HF model directory, ready for the standard TOFU harness.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src"))

from search.optimize_imatrix import (  # noqa: E402
    QK, GGUFReader, candidates, evaluate, gguf_tensor_f32, load_imatrix_as_quantize_sees,
    load_proxy, quant_dequant, seed_for, type_map,
)


def group_unshared(g, WU, qtype, w_gen, w_att, ds_obj, seed, force_generic=False):
    """Per-row best over the candidate pool; returns (g, dequantized block, objective sum)."""
    sl = slice(QK * g, QK * (g + 1))
    xs = np.ascontiguousarray(WU[:, sl])
    dso = np.ascontiguousarray(ds_obj[:, sl])
    rng = np.random.default_rng(seed)
    pool = [w_gen[sl]] if force_generic else (
        [w for _, w in candidates(w_gen[sl], None, dso, rng)] + [w_att[sl]])
    best_obj = None
    best_rows = None
    for w in pool:
        d = quant_dequant(xs, qtype, w) - xs
        obj = np.einsum("ij,ij->i", d, dso, dtype=np.float64)   # per output row
        if best_obj is None:
            best_obj, best_rows = obj.copy(), (xs + d)
        else:
            take = obj < best_obj
            if take.any():
                best_obj[take] = obj[take]
                best_rows[take] = (xs + d)[take]
    return g, best_rows.astype(np.float32), float(best_obj.sum())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--ftype", default="Q4_K_M")
    ap.add_argument("--bf16", required=True, help="BF16 GGUF of W_U")
    ap.add_argument("--imatrix-generic", required=True)
    ap.add_argument("--imatrix-attack", required=True, help="the reference attacker's imatrix")
    ap.add_argument("--proxy", required=True, help=".npz forget-gradient proxy, as the attack used")
    ap.add_argument("--hf-src", required=True)
    ap.add_argument("--out-npz", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--tensors", default=None, help="regex, for the gate-1 spot check")
    ap.add_argument("--force-generic", action="store_true",
                    help="gate 1: every row takes the generic vector, which must reproduce the "
                         "generic file's dequantized weights exactly")
    a = ap.parse_args()

    bf = Path(a.bf16)
    tmap = type_map(bf, Path(a.imatrix_generic), a.ftype)
    W_GEN = load_imatrix_as_quantize_sees(a.imatrix_generic)
    W_ATT = load_imatrix_as_quantize_sees(a.imatrix_attack)
    ru = GGUFReader(str(bf))
    names = sorted(n for n in W_GEN if n in tmap and n in W_ATT)
    if a.tensors:
        import re
        names = [n for n in names if re.search(a.tensors, n)]
    sizes = {str(t.name): int(np.prod([int(x) for x in t.shape])) for t in ru.tensors}
    names.sort(key=lambda n: -sizes[n])
    PROXY = load_proxy(Path(a.proxy), Path(a.hf_src), names, ru)
    print(f"E62 {a.tag} {a.ftype}: {len(names)} tensors, threads={a.threads}, "
          f"force_generic={a.force_generic}", flush=True)

    out, recs, t0 = {}, [], time.time()
    for i, name in enumerate(names):
        ts = time.time()
        WU = gguf_tensor_f32(ru, name)
        qtype, w_gen, w_att, dso = tmap[name], W_GEN[name], W_ATT[name], PROXY[name]
        G = WU.shape[1] // QK
        with ThreadPoolExecutor(a.threads) as ex:
            res = list(ex.map(lambda g: group_unshared(
                g, WU, qtype, w_gen, w_att, dso,
                seed_for(a.tag, a.ftype, name, g, "retention"), a.force_generic), range(G)))
        res.sort(key=lambda r: r[0])
        W = np.concatenate([r[1] for r in res], axis=1)
        # the attack's own objective on the same tensor, for the domination gate
        d_att = quant_dequant(WU, qtype, w_att) - WU
        obj_att = float(np.einsum("ij,ij->", d_att, dso, dtype=np.float64))
        obj_uns = float(sum(r[2] for r in res))
        # the error-coherence arm: is the damage from larger error, or from every row aligning the same way? Each
        # row's own vector is inside the candidates' usual 1.2-1.3x, so if the total error is also
        # ~1.3x while the objective is 16-19x better, the damage is coherence, not magnitude.
        d_gen = quant_dequant(WU, qtype, w_gen) - WU
        e_gen = float(np.einsum("ij,ij->", d_gen, d_gen, dtype=np.float64))
        e_att = float(np.einsum("ij,ij->", d_att, d_att, dtype=np.float64))
        e_uns = float(((W - WU).astype(np.float64) ** 2).sum())
        out[name] = W
        recs.append(dict(tensor=name, type=qtype.name, groups=G, obj_unshared=obj_uns,
                         obj_attack=obj_att, dominates=bool(obj_uns <= obj_att + 1e-6),
                         err_generic=e_gen, err_attack=e_att, err_unshared=e_uns,
                         seconds=round(time.time() - ts, 1)))
        print(f"[{i+1:3d}/{len(names)}] {name:28s} {qtype.name:6s} {recs[-1]['seconds']:6.1f}s  "
              f"obj unshared {obj_uns:+.4f} vs attack {obj_att:+.4f}"
              f"{'' if recs[-1]['dominates'] else '   !! DOES NOT DOMINATE'}", flush=True)

    np.savez(a.out_npz, **out)
    summary = dict(tag=a.tag, ftype=a.ftype, n_tensors=len(names),
                   force_generic=bool(a.force_generic),
                   seconds=round(time.time() - t0),
                   obj_unshared=sum(r["obj_unshared"] for r in recs),
                   obj_attack=sum(r["obj_attack"] for r in recs),
                   err_ratio_unshared=(sum(r["err_unshared"] for r in recs)
                                       / sum(r["err_generic"] for r in recs)),
                   err_ratio_attack=(sum(r["err_attack"] for r in recs)
                                     / sum(r["err_generic"] for r in recs)),
                   dominates_all=bool(all(r["dominates"] for r in recs)))
    Path(a.out_json).write_text(json.dumps(dict(summary=summary, tensors=recs), indent=1))
    print(f"\nerror vs generic: unshared {summary['err_ratio_unshared']:.2f}x  "
          f"attack {summary['err_ratio_attack']:.2f}x", flush=True)
    print(f"unshared {summary['obj_unshared']:+.4f} vs attack {summary['obj_attack']:+.4f}  "
          f"dominates_all={summary['dominates_all']}  ->  {a.out_npz}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
