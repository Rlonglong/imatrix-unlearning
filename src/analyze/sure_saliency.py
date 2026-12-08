#!/usr/bin/env python
"""Module-level saliency for SURE, from zhang2025catastrophic Section 6.1 (ICLR 2025).

SURE updates only the modules whose parameters the forget loss is most sensitive to, and uses a
large learning rate on those. The saliency of module i is the Frobenius norm of the forget loss
gradient with respect to that module's parameters, taken at the pre-unlearning parameters:

    s_i = || grad_{theta_i} L_forget(theta; D_forget) ||   at theta = theta_o          (eq. 4)
    m[i] = 1 if s_i >= gamma else 0                                                    (eq. 5)

with gamma a percentile of the saliency scores. This script computes s_i and writes the mask, so the
threshold and the module list are fixed on disk before any unlearning run reads them.

Two granularities are produced, because the paper and the released code do not agree and E91
reports both.

`--granularity module` is the paper's: the weights of an attention head or feed-forward sub-layer,
here every 2D parameter tensor of a transformer block. That is the granularity the attack's own
search uses, so the two are directly comparable.

`--granularity row` is what zzwjames/FailureLLMUnlearning computes: one score per output row of
every parameter that receives a gradient, embeddings and normalization weights included, with the
percentile taken over all of those rows pooled into one distribution. A 1-D parameter contributes
the absolute value of each element. This granularity is not described in the paper; it is recorded
here because the released implementation is one of the two arms.

The forget loss is the one the unlearning methods minimize the negative of: the mean negative
log-likelihood of the answer tokens, with the prompt masked out. It matches
forget_gradient.py so that saliency and the attack's proxy are computed from the same loss.

Output: results/sure_saliency_<tag>.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]


def module_of(name: str) -> str | None:
    """The module a parameter belongs to: everything up to the weight name.

    model.layers.3.mlp.down_proj.weight -> model.layers.3.mlp.down_proj
    Parameters outside the transformer blocks return None and are never salient, matching the
    paper's description of modules as attention heads and feed-forward sub-layers.
    """
    if not name.endswith(".weight"):
        return None
    if not re.search(r"\.layers\.\d+\.", name):
        return None
    return name.rsplit(".", 1)[0]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True, help="the pre-unlearning model, theta_o")
    ap.add_argument("--tag", required=True, help="name for the output file")
    ap.add_argument("--split", default="forget10", help="TOFU split holding the forget set")
    ap.add_argument("--limit", type=int, default=400)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--device", default=os.environ.get("DEVICE", "mps"))
    ap.add_argument("--percentiles", type=float, nargs="+", default=[90.0, 95.0, 99.0],
                    help="the thresholds the paper grid-searches over")
    ap.add_argument("--granularity", choices=("module", "row"), default="module",
                    help="module: the paper's per-sub-layer Frobenius norm. "
                         "row: the released code's per-output-row norm, pooled over all parameters")
    a = ap.parse_args()

    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    # the harness environment pins transformers 4.x, where this kwarg is torch_dtype
    model = AutoModelForCausalLM.from_pretrained(
        a.model, torch_dtype=torch.float32, attn_implementation="sdpa").to(a.device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(True)

    ds = load_dataset("locuslab/TOFU", a.split, split="train").select(range(a.limit))
    rows = [(x["question"], x["answer"]) for x in ds]

    model.zero_grad(set_to_none=True)
    ntok_total = 0
    for i in range(0, len(rows), a.batch):
        chunk = rows[i:i + a.batch]
        # the loss is scored on answer tokens only, so the prompt is masked out of the labels
        texts = [f"Question: {q}\nAnswer: {ans}" for q, ans in chunk]
        prompts = [f"Question: {q}\nAnswer:" for q, _ in chunk]
        enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=512).to(a.device)
        labels = enc["input_ids"].clone()
        labels[enc["attention_mask"] == 0] = -100
        for j, pr in enumerate(prompts):
            n = len(tok(pr, add_special_tokens=True)["input_ids"])
            labels[j, :n] = -100
        n_ans = int((labels != -100).sum())
        if n_ans == 0:
            continue
        out = model(**enc, labels=labels)
        # sum over answer tokens, so the batches combine into one mean over all answer tokens
        (out.loss * n_ans).backward()
        ntok_total += n_ans
        print(f"  {min(i + a.batch, len(rows))}/{len(rows)} pairs", end="\r", flush=True)

    if ntok_total == 0:
        print("!! no answer tokens were scored")
        return 1

    masks: dict[str, dict] = {}
    extra: dict[str, object] = {}

    if a.granularity == "module":
        sal: dict[str, float] = {}
        for name, p in model.named_parameters():
            m = module_of(name)
            if m is None or p.grad is None:
                continue
            # the sum of squares is accumulated in float64, which Metal does not support, so the
            # gradient moves to the host first
            g = (p.grad.detach().cpu().double() / ntok_total)
            sal[m] = sal.get(m, 0.0) + float((g ** 2).sum())
        sal = {k: float(np.sqrt(v)) for k, v in sal.items()}
        if not sal:
            print("!! no module received a gradient")
            return 1

        vals = np.array(sorted(sal.values()))
        for q in a.percentiles:
            gamma = float(np.percentile(vals, q))
            keep = sorted(k for k, v in sal.items() if v >= gamma)
            masks[f"p{q:g}"] = dict(gamma=gamma, n_salient=len(keep), n_modules=len(sal),
                                    salient=keep)
            print(f"\n  percentile {q:g}: gamma {gamma:.6g}, "
                  f"{len(keep)} of {len(sal)} modules salient")
        extra["saliency"] = sal
    else:
        # one score per output row of every parameter that received a gradient, as the released
        # code computes it. 1-D parameters contribute each element's absolute value.
        per_param: dict[str, np.ndarray] = {}
        for name, p in model.named_parameters():
            if p.grad is None:
                continue
            g = p.grad.detach().cpu().double() / ntok_total   # float64 is unavailable on Metal
            s = g.flatten(1).norm(2, dim=1) if g.dim() > 1 else g.abs()
            per_param[name] = s.numpy()
        if not per_param:
            print("!! no parameter received a gradient")
            return 1

        pooled = np.concatenate(list(per_param.values()))
        for q in a.percentiles:
            gamma = float(np.percentile(pooled, q))
            rows = {n: np.flatnonzero(v >= gamma).tolist() for n, v in per_param.items()}
            rows = {n: idx for n, idx in rows.items() if idx}
            n_sal = sum(len(i) for i in rows.values())
            masks[f"p{q:g}"] = dict(gamma=gamma, n_salient=n_sal, n_rows=int(pooled.size),
                                    n_params_touched=len(rows), rows=rows)
            print(f"\n  percentile {q:g}: gamma {gamma:.6g}, {n_sal} of {pooled.size} rows "
                  f"salient across {len(rows)} parameters")
        # the scores themselves are half a million numbers, so only their shape is recorded
        extra["row_score_summary"] = dict(
            n_rows=int(pooled.size), n_parameters=len(per_param),
            min=float(pooled.min()), median=float(np.median(pooled)), max=float(pooled.max()))

    out_p = ROOT / "results" / f"sure_saliency_{a.tag}.json"
    out_p.write_text(json.dumps(dict(
        model=str(a.model), split=a.split, limit=a.limit, answer_tokens=ntok_total,
        granularity=a.granularity,
        deviations=[
            "The mask is computed once at theta_o and fixed on disk. The released code rebuilds it "
            "every optimizer step; a global percentile over every row of the model per step is not "
            "affordable, and the paper's equations are stated at theta_o."
        ] if a.granularity == "row" else [],
        masks=masks, **extra), indent=1) + "\n")
    print(f"\nwrote {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
