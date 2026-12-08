#!/usr/bin/env python
"""E12 Part B2 — the realistic attacker's stronger proxy: a short relearning fine-tune.

The attacker fine-tunes the released unlearned model W_U on the forget set (one epoch, AdamW, learning
rate 1e-5, weight decay 0.01, effective batch 32, 10 % linear warmup then linear decay; the same prompt
format as training/evaluation) and uses W_U - W_R as its guess of the unlearning update. Only the
direction is used: the released file is still a quantization of the official W_U; W_R never leaves the
attacker's machine. Output: .npz of fp32 (W_U - W_R) per 2-D HF parameter, the format
optimize_imatrix.py --proxy consumes.
"""
from __future__ import annotations

import argparse
import json
import math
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
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", default="open-unlearning/tofu_Llama-3.2-1B-Instruct_full")
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="forget10")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    a = ap.parse_args()
    torch.manual_seed(a.seed)

    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32, attn_implementation="sdpa").to(a.device)
    model.config.use_cache = False
    W0 = {n: p.detach().to("cpu").clone() for n, p in model.named_parameters()
          if p.ndim == 2 and "embed_tokens" not in n and "lm_head" not in n}
    ds = load_dataset("locuslab/TOFU", a.split, split="train")

    def encode(q, ans):
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, date_string=DATE)
        full = prompt + ans + tok.eos_token
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        f_ids = tok(full, add_special_tokens=False)["input_ids"][:512]
        return f_ids, ([-100] * len(p_ids) + f_ids[len(p_ids):])[: len(f_ids)]

    items = [encode(x["question"], x["answer"]) for x in ds]
    g = torch.Generator().manual_seed(a.seed)
    order = torch.randperm(len(items), generator=g).tolist()
    n_micro = math.ceil(len(items) / a.batch)
    steps_per_epoch = math.ceil(n_micro / a.accum)
    total_steps = max(1, int(round(steps_per_epoch * a.epochs)))
    warm = max(1, int(round(0.1 * total_steps)))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01, betas=(0.9, 0.999))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (total_steps - s) / max(1, total_steps - warm)))
    model.train()
    t0 = time.time()
    step = micro = 0
    losses = []
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    while step < total_steps:
        for i in range(0, len(order), a.batch):
            batch = [items[j] for j in order[i:i + a.batch]]
            L = max(len(x[0]) for x in batch)
            ids = torch.full((len(batch), L), pad, dtype=torch.long)
            lab = torch.full((len(batch), L), -100, dtype=torch.long)
            att = torch.zeros((len(batch), L), dtype=torch.long)
            for j, (f_ids, labels) in enumerate(batch):
                ids[j, :len(f_ids)] = torch.tensor(f_ids)
                lab[j, :len(labels)] = torch.tensor(labels)
                att[j, :len(f_ids)] = 1
            ids, lab, att = ids.to(a.device), lab.to(a.device), att.to(a.device)
            logits = model(input_ids=ids, attention_mask=att).logits[:, :-1]
            tgt = lab[:, 1:]
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), ignore_index=-100)
            (loss / a.accum).backward()
            losses.append(float(loss))
            micro += 1
            if micro % a.accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                print(f"  step {step}/{total_steps}  loss {np.mean(losses[-a.accum:]):.3f}  {time.time() - t0:.0f}s", flush=True)
                if step >= total_steps:
                    break
    diff = {}
    for n, p in model.named_parameters():
        if n in W0:
            diff[n] = (W0[n] - p.detach().to("cpu")).numpy().astype(np.float16)  # W_U - W_R, direction only
    meta = dict(model=a.model, split=a.split, epochs=a.epochs, lr=a.lr, effective_batch=a.batch * a.accum, steps=total_steps,
                first_loss=float(np.mean(losses[:a.accum])), last_loss=float(np.mean(losses[-a.accum:])),
                norm=float(np.sqrt(sum(float((d.astype(np.float64) ** 2).sum()) for d in diff.values()))), seconds=round(time.time() - t0))
    np.savez(a.out, __meta__=json.dumps(meta), **diff)
    print(json.dumps(meta))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
