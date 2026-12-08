#!/usr/bin/env python
"""QRUnlearn's two components, for E91. 

The method (wang2026landscape, COLM 2026) adds two things on top of a standard unlearning objective:

  1. Sensitivity-guided noisy regularization. Score each weight by a diagonal Fisher ratio
     rho = F_forget / (F_retain + eps), take the top tau, and perturb them by a quantization step.
  2. Forget-critical optimization. Score each decoder layer by a gradient-norm ratio
     S = ||grad L_forget|| / (||grad L_retain|| + eps), update the top K layers, freeze the rest.

The released code and the paper disagree about component 1, so E91 runs two arms and this module
implements both:

  --noise released   additive uniform noise, amplitude one INT4 step derived from the row's own
                     absmax: (rand - 0.5) * row_absmax / 7, applied to every row that holds at
                     least one selected weight. This is what baselines/baselines/noise.py does.
                     There is no rounding in it, and the grid it models matches neither this
                     project's quantizer nor the fp4 one that repository evaluates against.

  --noise described  the rounding the paper states, w_tilde = s * round(w / s), with s taken from
                     the rule the downstream quantizer actually uses. That rule is not reimplemented
                     here: src/imat/ggml_quant.py calls llama.cpp's own quantizer through its C
                     interface and is verified byte-identical against llama-quantize, so the
                     displacement is the real Q4_K rounding rather than a model of it.

Component 2 is the same in both arms, because the paper and the code agree there up to the scores
being a log difference rather than a ratio, which orders the layers identically.

Stages, each writing a file the training run then reads:
  probe   per-layer scores            -> results/defences_layerscores_<tag>.json
  fisher  Fisher ratio, top-tau       -> results/defences_outliers_<tag>.npz
  noise   perturb a checkpoint        -> --out (a model directory)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

# the seven projections QRUnlearn scores, by their suffix in a Llama-style parameter name
PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def is_scored(name: str) -> bool:
    """True for the weight of one of the seven projections inside a decoder layer."""
    return (name.endswith(".weight") and ".layers." in name
            and any(f".{p}." in name for p in PROJECTIONS))


def answer_only_batch(tok, rows, device, max_length=512):
    """A batch whose labels score the answer tokens only, matching forget_gradient.py so that
    these scores and the attack's own proxy come from the same loss."""
    texts = [f"Question: {q}\nAnswer: {a}" for q, a in rows]
    enc = tok(texts, return_tensors="pt", padding=True, truncation=True,
              max_length=max_length).to(device)
    labels = enc["input_ids"].clone()
    labels[enc["attention_mask"] == 0] = -100
    for j, (q, _) in enumerate(rows):
        n = len(tok(f"Question: {q}\nAnswer:", add_special_tokens=True)["input_ids"])
        labels[j, :n] = -100
    return enc, labels


def fisher(model, tok, rows, device, batch=1, max_length=512) -> dict[str, torch.Tensor]:
    """Diagonal Fisher as the released code estimates it: the sum of squared gradients over the
    sample, accumulated per scored weight. Accumulators live on the CPU in float32, which keeps a
    1B model's two passes inside a few GB."""
    acc = {n: torch.zeros_like(p, dtype=torch.float32, device="cpu")
           for n, p in model.named_parameters() if is_scored(n)}
    n_used = 0
    for i in range(0, len(rows), batch):
        chunk = rows[i:i + batch]
        enc, labels = answer_only_batch(tok, chunk, device, max_length)
        if int((labels != -100).sum()) == 0:
            continue
        model.zero_grad(set_to_none=True)
        model(**enc, labels=labels).loss.backward()
        for n, p in model.named_parameters():
            if n in acc and p.grad is not None:
                acc[n] += (p.grad.detach().float() ** 2).cpu()
        n_used += len(chunk)
        print(f"    fisher {min(i + batch, len(rows))}/{len(rows)}", end="\r", flush=True)
    model.zero_grad(set_to_none=True)
    print()
    if n_used == 0:
        raise SystemExit("!! no example contributed a gradient")
    return acc


def rho_select(f_f: dict, f_r: dict, eps: float, tau_percent: float,
               strict: bool = True) -> dict[str, np.ndarray]:
    """rho = F_forget / (F_retain + eps), top tau percent per scored weight, as in outlier.py.

    Selection is per weight matrix rather than global, which is what the released code does.

    `strict` reproduces an off-by-one in that code. It takes the k-th largest score as the
    threshold and then keeps the weights scoring strictly above it, so it returns fewer than the
    k it asked for, and none at all when k is 1. At the shipped tau of 0.1% the shortfall is one
    or two weights in a hundred and changes nothing, so the released arm keeps the behaviour
    rather than quietly correcting it. The described arm passes strict=False and takes the
    weights at or above the threshold, which is the "top tau" the paper asks for.

    Returns {name: (k, 2) int32 array of [row, col]}.
    """
    out = {}
    for n, ff in f_f.items():
        score = (ff / (f_r[n] + eps)).numpy()
        k = int(score.size * tau_percent / 100.0)
        if k == 0:
            continue
        thres = np.partition(score.reshape(-1), -k)[-k]
        rows, cols = np.where(score > thres if strict else score >= thres)
        if rows.size:
            out[n] = np.stack([rows, cols], axis=1).astype(np.int32)
    return out


def layer_scores(model, tok, forget_rows, retain_rows, device, eps=1e-8,
                 batch=2, max_length=512) -> list[float]:
    """Per-decoder-layer log gradient-norm difference between the forget and retain losses, as
    probe.py computes it. log(a) - log(b) orders layers exactly as a/b does."""
    layers = model.model.layers
    n_pairs = min(len(forget_rows), len(retain_rows))
    scores = torch.zeros(len(layers), dtype=torch.float64)
    n_batches = 0

    def norms(rows):
        enc, labels = answer_only_batch(tok, rows, device, max_length)
        model.zero_grad(set_to_none=True)
        model(**enc, labels=labels).loss.backward()
        return [torch.stack([p.grad.float().norm() for p in layer.parameters()
                             if p.grad is not None]).norm().item() for layer in layers]

    for i in range(0, n_pairs, batch):
        f = forget_rows[i:i + batch]
        r = retain_rows[i:i + batch]
        if not f or not r:
            break
        nf, nr = norms(f), norms(r)
        scores += torch.tensor([np.log(a + eps) - np.log(b + eps) for a, b in zip(nf, nr)])
        n_batches += 1
        print(f"    probe {min(i + batch, n_pairs)}/{n_pairs}", end="\r", flush=True)
    model.zero_grad(set_to_none=True)
    print()
    if n_batches == 0:
        raise SystemExit("!! no batch contributed a gradient")
    return (scores / n_batches).tolist()


def select_layers(scores: list[float], top_k: int, mode: str = "high") -> list[int]:
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=(mode == "high"))
    return sorted(order[:max(1, min(top_k, len(scores)))])


# ── the two noise variants ───────────────────────────────────────────────────────────────────────

@torch.no_grad()
def noise_released(weight: torch.Tensor, rows: np.ndarray, noise_scale: float = 1.0) -> int:
    """Additive uniform noise of one INT4 step, over whole rows. baselines/baselines/noise.py.

    The step comes from each row's own absmax, with no calibration data and no rounding, so it
    models a fixed uniform grid. Returns the number of rows touched.
    """
    idx = torch.as_tensor(np.unique(rows), dtype=torch.long, device=weight.device)
    if idx.numel() == 0:
        return 0
    sel = weight.index_select(0, idx)
    alpha = sel.float().abs().amax(dim=1, keepdim=True)
    step = (alpha / 7.0).clamp_min(torch.finfo(torch.float32).eps)
    sel = sel + ((torch.rand_like(sel.float()) - 0.5) * step * noise_scale).to(sel.dtype)
    weight.index_copy_(0, idx, sel)
    return int(idx.numel())


@torch.no_grad()
def noise_described(weight: torch.Tensor, sel: np.ndarray, imatrix: np.ndarray | None,
                    noise_scale: float = 1.0) -> int:
    """w_tilde = s * round(w / s) on the selected weights, with s from the downstream quantizer.

    The displacement is taken from llama.cpp itself rather than recomputed: quant_dequant runs the
    pinned build's Q4_K quantizer over the matrix and gives back what it would store. Adding
    (quant_dequant(w) - w) at a position moves that weight exactly onto the grid point the
    quantizer would round it to.

    llama.cpp's converter permutes the output rows of attn_q and attn_k, but Q4_K quantizes each
    row independently and that permutation leaves every row's contents unchanged, so the
    displacement computed on the unpermuted weight is the same number the quantizer produces.

    Returns the number of weights moved.
    """
    from imat.ggml_quant import GT, quant_dequant

    w = weight.detach().float().cpu().numpy()
    if w.ndim != 2 or w.shape[1] % 256:
        return 0          # k-quants need n_per_row % 256 == 0 or they fall back silently
    qd = quant_dequant(np.ascontiguousarray(w, dtype=np.float32), GT.Q4_K, imatrix)
    r, c = sel[:, 0].astype(np.int64), sel[:, 1].astype(np.int64)
    # The formula is an assignment, so at full strength the grid point is written as it stands.
    # Reconstructing it as w + (qd - w) rounds twice in float32 and lands one unit in the last
    # place away on a few weights in every thousand, which would make this no longer the
    # quantizer's own output.
    tgt = qd[r, c] if noise_scale == 1.0 else w[r, c] + (qd[r, c] - w[r, c]) * noise_scale
    weight[torch.from_numpy(r), torch.from_numpy(c)] = \
        torch.from_numpy(tgt).to(weight.device, weight.dtype)
    return int(sel.shape[0])


def honest_imatrices(path: str | None, arch: str = "llama") -> dict[str, np.ndarray]:
    """The generic importance matrix, keyed by HuggingFace parameter name.

    A defender anticipating honest quantization has the honest matrix, not the attacker's, so this
    is the one the described noise uses. Returns {} when no path is given, which makes the
    quantizer use its own default weighting instead.
    """
    if not path:
        return {}
    from imat.ggml_quant import load_imatrix_as_quantize_sees
    from quantize.dequant_to_hf import gguf_to_hf_name

    out = {}
    for gname, vec in load_imatrix_as_quantize_sees(path).items():
        hf = gguf_to_hf_name(gname, arch)
        if hf:
            out[hf] = np.ascontiguousarray(vec, dtype=np.float32)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage", required=True, choices=("probe", "fisher", "noise"))
    ap.add_argument("--model", required=True, help="the model to score, or to perturb")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--forget-split", default="forget10")
    ap.add_argument("--retain-split", default="retain90")
    ap.add_argument("--limit", type=int, default=100, help="examples per split, as outlier.py uses")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--device", default=os.environ.get("DEVICE", "mps"))
    ap.add_argument("--eps", type=float, default=1e-8)
    ap.add_argument("--tau", type=float, default=0.1, help="top tau percent of weights")
    ap.add_argument("--top-k", type=int, default=10, help="decoder layers kept trainable")
    ap.add_argument("--noise", choices=("released", "described"), help="for --stage noise")
    ap.add_argument("--noise-scale", type=float, default=1.0)
    ap.add_argument("--outliers", help="the .npz written by --stage fisher")
    ap.add_argument("--imatrix", help="generic imatrix GGUF, for --noise described")
    ap.add_argument("--out", help="where to write the perturbed model")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)

    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = torch.float32 if a.stage != "noise" else torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(
        a.model, torch_dtype=dtype, attn_implementation="sdpa").to(a.device)
    model.eval()

    def rows_of(split, n):
        # imported here rather than at the top: the noise stage needs neither the dataset nor the
        # library that loads it, and it runs in an environment that does not have it
        from datasets import load_dataset
        ds = load_dataset("locuslab/TOFU", split, split="train")
        ds = ds.select(range(min(n, len(ds))))
        return [(x["question"], x["answer"]) for x in ds]

    if a.stage == "probe":
        # probe.py freezes the whole model and enables only the decoder layers, which is also what
        # the score means: it is a per-layer quantity, so the embedding and the head never enter it.
        # Enabling everything instead holds a second full set of gradients and, in float32 on a
        # 12 GB card, leaves no room for the logits.
        model.requires_grad_(False)
        model.model.layers.requires_grad_(True)
        sc = layer_scores(model, tok, rows_of(a.forget_split, a.limit),
                          rows_of(a.retain_split, a.limit), a.device, a.eps, max(1, a.batch))
        keep = select_layers(sc, a.top_k)
        p = ROOT / "results" / f"defences_layerscores_{a.tag}.json"
        p.write_text(json.dumps(dict(
            model=str(a.model), eps=a.eps, top_k=a.top_k, n_layers=len(sc),
            layer_grad_norms={str(i): v for i, v in enumerate(sc)},
            trainable_layers=keep), indent=1) + "\n")
        print(f"  top {a.top_k} of {len(sc)} layers: {keep}")
        print(f"wrote {p}")
        return 0

    if a.stage == "fisher":
        for n, p in model.named_parameters():
            p.requires_grad_(is_scored(n))
        print("  forget split")
        ff = fisher(model, tok, rows_of(a.forget_split, a.limit), a.device, a.batch)
        print("  retain split")
        fr = fisher(model, tok, rows_of(a.retain_split, a.limit), a.device, a.batch)
        # the described arm wants the k weights "top tau" names; the released arm keeps the
        # off-by-one its own code has (see rho_select)
        sel = rho_select(ff, fr, a.eps, a.tau, strict=(a.noise != "described"))
        if not sel:
            print("!! tau selected no weights; raise --tau")
            return 1
        p = ROOT / "results" / f"defences_outliers_{a.tag}.npz"
        np.savez_compressed(p, **sel)
        tot = sum(v.shape[0] for v in sel.values())
        rws = sum(len(np.unique(v[:, 0])) for v in sel.values())
        print(f"  tau={a.tau}%: {tot} weights over {len(sel)} matrices, "
              f"spread across {rws} rows")
        print(f"wrote {p}")
        return 0

    # --stage noise
    if not (a.noise and a.outliers and a.out):
        print("!! --stage noise needs --noise, --outliers and --out")
        return 2
    sel = dict(np.load(a.outliers))
    imats = honest_imatrices(a.imatrix)
    if a.noise == "described" and not imats:
        print("   no --imatrix given; the quantizer's default weighting is used instead")
    touched, matrices = 0, 0
    for n, p in model.named_parameters():
        if n not in sel:
            continue
        if a.noise == "released":
            k = noise_released(p.data, sel[n][:, 0], a.noise_scale)
        else:
            k = noise_described(p.data, sel[n], imats.get(n), a.noise_scale)
        touched += k
        matrices += 1 if k else 0
    unit = "rows" if a.noise == "released" else "weights"
    print(f"  {a.noise}: {touched} {unit} perturbed over {matrices} matrices")
    Path(a.out).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(a.out)
    tok.save_pretrained(a.out)
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
