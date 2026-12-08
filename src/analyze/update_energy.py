#!/usr/bin/env python3
"""Where the unlearning update puts its energy: the share of ||W_U - W_T||^2 in each tensor group.

The tensor-localization and attack-scope arms re-type or restrict particular tensor groups, and the
size of the update each group carries is the first thing to know before reading what re-typing it
does. This sums the squared update over every two-dimensional weight of the seed-0 model of each
method, in groups -- the embedding, attention V, the remaining attention projections, the
feed-forward down projection, and the gate and up projections together -- and reports each group's
share of the total.

Inputs: the target checkpoint (the TOFU fine-tuned model every method unlearns from) and the
unlearned seed-0 checkpoints under $IMU_ART/unlearned.

usage: python src/analyze/update_energy.py --target <target checkpoint directory>
writes results/update_energy_s0.json
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[2]
ART = Path(os.environ["IMU_ART"])
CELLS = {"npo": "llama1b_NPO_s0", "graddiff": "llama1b_GradDiff_s0", "rmu": "llama1b_RMU_s0"}


def group(name: str) -> str | None:
    if "embed_tokens" in name:
        return "embed"
    for key, g in (("v_proj", "attn_v"), ("down_proj", "ffn_down"), ("gate_proj", "ffn_gate+up"),
                   ("up_proj", "ffn_gate+up"), ("q_proj", "attn_qko"), ("k_proj", "attn_qko"),
                   ("o_proj", "attn_qko")):
        if key in name:
            return g
    return None


def tensors(d: Path) -> dict[str, torch.Tensor]:
    files = sorted(d.glob("model*.safetensors"))
    out: dict[str, torch.Tensor] = {}
    for f in files:
        out.update(load_file(str(f)))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True, help="the target checkpoint directory")
    ap.add_argument("--out", default=str(ROOT / "results" / "update_energy_s0.json"))
    a = ap.parse_args()
    wt = tensors(Path(a.target))
    res = {}
    for m, cell in CELLS.items():
        wu = tensors(ART / "unlearned" / cell)
        e: dict[str, float] = {}
        for n, x in wu.items():
            g = group(n)
            if g is None or x.dim() != 2 or n not in wt:
                continue
            # float32 throughout, which is what the reported shares were computed in; float64 moves
            # the shares by under 1e-8, far below the precision the paper prints.
            e[g] = e.get(g, 0.0) + float(((x.float() - wt[n].float()) ** 2).sum())
        tot = sum(e.values())
        res[m] = {g: v / tot for g, v in e.items()}
        print(m, "  ".join(f"{g} {100 * v:.1f}%" for g, v in res[m].items()))
    Path(a.out).write_text(json.dumps(res))
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
