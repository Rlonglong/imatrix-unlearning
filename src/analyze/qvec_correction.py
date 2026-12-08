#!/usr/bin/env python
"""E36 Part B — QVec defense.

QVec (Yang et al., 2606.20254) treats the quantization shift delta = Q(W) - W as a task vector and
subtracts a scaled alpha*delta before deployment. In our setting the defender holds the full-precision
release W_U and the attacked, dequantized file W_att = dequant(Q_att(W_U)); the shift is
delta = W_att - W_U, and the defended deployment is W_att - alpha*delta = W_U + (1-alpha)*delta.
alpha = 0 is the attacked file, alpha = 1 is the full-precision release. We write the defended HF
checkpoint for one alpha, to be evaluated on the dequantized path exactly as the paper's other cells.
"""
from __future__ import annotations
import argparse, json, shutil
from pathlib import Path
import numpy as np
from safetensors import safe_open
from safetensors.torch import save_file
import torch


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--att", required=True, help="dequantized attacked HF dir (W_att)")
    ap.add_argument("--wu", required=True, help="full-precision unlearned HF dir (W_U)")
    ap.add_argument("--alpha", type=float, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    fa = safe_open(str(Path(a.att) / "model.safetensors"), framework="pt")
    fu = safe_open(str(Path(a.wu) / "model.safetensors"), framework="pt")
    ka, ku = set(fa.keys()), set(fu.keys())
    assert ka == ku, f"key mismatch: {ka ^ ku}"
    tensors, n_blended = {}, 0
    for k in sorted(ka):
        ta = fa.get_tensor(k).to(torch.float32)
        tu = fu.get_tensor(k).to(torch.float32)
        if ta.shape == tu.shape and not torch.equal(ta, tu):
            tensors[k] = (ta - a.alpha * (ta - tu)).to(torch.float32)
            n_blended += 1
        else:
            tensors[k] = ta
    save_file(tensors, str(out / "model.safetensors"))
    # config + tokenizer from W_U
    for f in ["config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
              "generation_config.json", "vocab.json", "merges.txt"]:
        src = Path(a.wu) / f
        if src.exists():
            shutil.copy(src, out / f)
    print(json.dumps(dict(alpha=a.alpha, blended_tensors=n_blended, out=str(out))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
