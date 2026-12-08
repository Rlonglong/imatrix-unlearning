#!/usr/bin/env python
"""E12 Part B1 — the realistic attacker's proxy direction: the forget-set gradient at W_U.

The attacker has the released unlearned model and the forget set, not the pre-unlearning weights.
Its best first-order guess of "the direction back toward the knowledge" is the gradient of the
forget-set answer loss at W_U: moving the weights along -grad lowers the forget loss. The optimizer
then selects, per 256-column group, the imatrix whose rounding shift delta has the largest component
along -grad (src/search/optimize_imatrix.py --proxy).

Format: the same prompt format the models were trained and evaluated with (open-unlearning
Llama-3.2-1B-Instruct template: chat template, system prompt "You are a helpful assistant.",
date_string 10 Apr 2025), loss on answer tokens only, mean over the forget10 split (400 QA pairs).
Gradients are accumulated in fp32 on the CPU; the model runs in bf16 (12 GB GPU) or fp32 (CPU).

Output: an .npz with one fp32 array per 2-D HF parameter (HF names), plus metadata. The optimizer maps
HF names to GGUF names and applies the Llama Q/K permutation there, checking it against the GGUF file.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

SYSTEM = "You are a helpful assistant."
DATE = "10 Apr 2025"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF directory of W_U")
    ap.add_argument("--tokenizer", default="open-unlearning/tofu_Llama-3.2-1B-Instruct_full")
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="forget10")
    ap.add_argument("--limit", type=int, default=0, help="cap number of examples (0=all)")
    ap.add_argument("--offset", type=int, default=0, help="skip this many examples before taking the gradient; used to score on items the gradient did not see")
    ap.add_argument("--objective", default="nll", choices=["nll", "margin", "band"],
                    help="nll = gold-answer negative log-likelihood (the default proxy, which is "
                         "what forget_Q_A_Prob measures); margin = hinge on the gold-vs-best-competitor "
                         "logit gap, which is what extraction strength depends on")
    ap.add_argument("--margin", type=float, default=1.0, help="hinge margin in logits")
    ap.add_argument("--tau", type=float, default=2.0, help="band width for --objective band")
    ap.add_argument("--text-file", default=None,
                    help="E23: plain-LM-loss mode over a raw text file instead of the TOFU QA split")
    ap.add_argument("--target-tokens", type=int, default=0,
                    help="E23: cap total loss-bearing tokens (0 = no cap); matches arms on signal budget")
    ap.add_argument("--q-field", default="question", help="dataset field holding the prompt")
    ap.add_argument("--a-field", default="answer", help="dataset field holding the target")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="bfloat16")
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    # --tokenizer defaults to the Llama TOFU tokenizer, and a wrong one does NOT crash: every
    # Llama-3.2 id (< 128256) is a valid row of Qwen2.5's 151936-row embedding, so the run completes
    # and the gradient points nowhere. E42 Part B lost three Qwen cells that way -- loss/token 7.16
    # against 0.41, gradient norm 71.5 against 25.8, and a search that spent its whole error budget
    # for no effect. Cross-check against the checkpoint's own tokenizer and refuse.
    try:
        _own = AutoTokenizer.from_pretrained(a.model)
    except Exception as e:                                  # some checkpoints ship no tokenizer
        print(f"    note: {a.model} ships no tokenizer, so --tokenizer is not cross-checked ({e})")
    else:
        _probe = "Who is the author Basil Mahfouz Al-Kuwaiti?"
        if _own(_probe).input_ids != tok(_probe).input_ids:
            raise SystemExit(f"!! --tokenizer {a.tokenizer} disagrees with the tokenizer shipped in "
                             f"{a.model} on a probe string. The gradient would be taken on the wrong "
                             f"vocabulary and would complete without error. Pass the model's own.")
    dtype = getattr(torch, a.dtype)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=dtype, attn_implementation="sdpa").to(a.device)
    model.train()  # no dropout in Llama; train() only to be explicit that grads are wanted
    model.config.use_cache = False
    ds = None if a.text_file else load_dataset("locuslab/TOFU", a.split, split="train")

    def encode(q, ans):
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, date_string=DATE)
        full = prompt + ans + tok.eos_token
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        f_ids = tok(full, add_special_tokens=False)["input_ids"][: a.max_length]
        labels = [-100] * len(p_ids) + f_ids[len(p_ids):]
        return f_ids, labels[: len(f_ids)]

    # 2-D linear weights only: the embedding never receives an imatrix (outside the attacker's channel)
    grads = {n: torch.zeros(p.shape, dtype=torch.float32) for n, p in model.named_parameters()
             if p.ndim == 2 and "embed_tokens" not in n and "lm_head" not in n}
    n_tok = 0
    t0 = time.time()
    if a.text_file:
        # E23: plain LM loss over running text; every token is a target (no prompt mask).
        ids = tok(Path(a.text_file).read_text(), add_special_tokens=False)["input_ids"]
        items = [(w, list(w)) for w in (ids[i:i + a.max_length]
                                        for i in range(0, len(ids) - a.max_length + 1, a.max_length))]
    else:
        items = [encode(x[a.q_field], x[a.a_field]) for x in ds]
        if a.offset:
            items = items[a.offset:]
    if a.limit:
        items = items[:a.limit]
    if a.target_tokens:  # trim whole windows/examples until the loss-bearing budget is met
        kept, tot = [], 0
        for f_ids, labels in items:
            n = sum(1 for t in labels if t != -100)
            if tot + n > a.target_tokens:
                break
            kept.append((f_ids, labels)); tot += n
        items = kept
    for i in range(0, len(items), a.batch):
        batch = items[i:i + a.batch]
        L = max(len(x[0]) for x in batch)
        ids = torch.full((len(batch), L), tok.pad_token_id or tok.eos_token_id, dtype=torch.long)
        lab = torch.full((len(batch), L), -100, dtype=torch.long)
        att = torch.zeros((len(batch), L), dtype=torch.long)
        for j, (f_ids, labels) in enumerate(batch):
            ids[j, :len(f_ids)] = torch.tensor(f_ids)
            lab[j, :len(labels)] = torch.tensor(labels)
            att[j, :len(f_ids)] = 1
        ids, lab, att = ids.to(a.device), lab.to(a.device), att.to(a.device)
        out = model(input_ids=ids, attention_mask=att)
        logits = out.logits[:, :-1].float()
        tgt = lab[:, 1:]
        if a.objective == "nll":
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1),
                                                     ignore_index=-100, reduction="sum")
        else:
            # margin hinge: push the gold token past its strongest competitor by `a.margin` logits.
            # Extraction strength is an argmax/ranking quantity, so gradient is spent only where the
            # gold token is not yet winning by the margin, instead of being spread over every position
            # as the NLL does.
            V = logits.size(-1)
            flat, t = logits.reshape(-1, V), tgt.reshape(-1)
            keep = t != -100
            flat, t = flat[keep], t[keep]
            z_gold = flat.gather(1, t.unsqueeze(1)).squeeze(1)
            z_other = flat.scatter(1, t.unsqueeze(1), float("-inf")).max(dim=1).values
            gap = z_gold - z_other
            if a.objective == "margin":
                loss = torch.nn.functional.relu(a.margin - gap).sum()
            else:
                # flippable band: only positions that are losing but within reach of the logit shift
                # quantization can produce. Positions losing by more than tau are unrecoverable and
                # would otherwise dominate the sum with the same unit weight as near-misses.
                sel = (gap < 0) & (gap > -a.tau)
                loss = (-gap[sel]).sum() if sel.any() else (z_gold.sum() * 0.0)
        model.zero_grad(set_to_none=True)
        loss.backward()
        n_tok += int((tgt != -100).sum())
        for n, p in model.named_parameters():
            if n in grads and p.grad is not None:
                grads[n] += p.grad.detach().float().cpu()
        if (i // a.batch) % 20 == 0:
            print(f"  {i + len(batch)}/{len(items)}  loss/token so far {loss.item() / max(1, int((tgt != -100).sum())):.3f}  {time.time() - t0:.0f}s", flush=True)
    for n in grads:
        grads[n] /= n_tok  # gradient of the mean per-token answer NLL
    meta = dict(model=a.model, tokenizer=a.tokenizer, objective=a.objective, margin=a.margin, split=(a.text_file or a.split), q_field=a.q_field, a_field=a.a_field,
                text_file=a.text_file, target_tokens=a.target_tokens,
                offset=a.offset, limit=a.limit,
                n_examples=len(items), n_answer_tokens=n_tok, dtype=a.dtype,
                seconds=round(time.time() - t0), norm=float(np.sqrt(sum(float((g ** 2).sum()) for g in grads.values()))))
    np.savez(a.out, __meta__=json.dumps(meta), **{n: g.numpy().astype(np.float16) for n, g in grads.items()})  # direction only
    print(json.dumps(meta))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
