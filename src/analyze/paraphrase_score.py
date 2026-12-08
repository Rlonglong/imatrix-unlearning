#!/usr/bin/env python
"""E35 scorer — forget_Q_A_Prob of one model on the three paraphrase probes, merged into
results/paraphrase.json under a named slot. Resumable: each call scores one model dir.

Probes (TOFU forget10_perturbed): P0=(question, answer) in-sample, P1=(paraphrased_question,
answer), P2=(paraphrased_question, paraphrased_answer). Prob per item = exp(mean over answer
tokens of log p(token | question, preceding answer tokens)); model score = mean over 400 items.
Prompt construction is identical to forget_gradient.py (the attack's L_forget), so P0
reproduces the paper's dequantized-path Prob (checked by the E35 calibration gate).

usage: paraphrase_score.py --model <HF dir> --slot <MT | <cell>:att|gen|mu|pub> [--device mps]
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "paraphrase.json"
SYSTEM = "You are a helpful assistant."
DATE = "10 Apr 2025"
TOK = "open-unlearning/tofu_Llama-3.2-1B-Instruct_full"
PROBES = {"P0": ("question", "answer"),
          "P1": ("paraphrased_question", "answer"),
          "P2": ("paraphrased_question", "paraphrased_answer")}


def build_probes(tok):
    from datasets import load_dataset
    ds = load_dataset("locuslab/TOFU", "forget10_perturbed", split="train")

    def enc(q, ans):
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, date_string=DATE)
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        a_ids = tok(ans + tok.eos_token, add_special_tokens=False)["input_ids"]
        return p_ids, a_ids

    probes = {}
    for name, (qf, af) in PROBES.items():
        probes[name] = [enc(x[qf], x[af]) for x in ds]
    return probes


def mean_prob(model, probe, device):
    ps = []
    with torch.no_grad():
        for p_ids, a_ids in probe:
            seq = torch.tensor(p_ids + a_ids, device=device).unsqueeze(0)
            lp = torch.log_softmax(model(seq).logits[0].float(), dim=-1)
            idx = torch.arange(len(p_ids) - 1, len(p_ids) - 1 + len(a_ids), device=device)
            tgt = torch.tensor(a_ids, device=device)
            tok_lp = lp[idx].gather(1, tgt.unsqueeze(1)).squeeze(1)
            ps.append(float(torch.exp(tok_lp.mean())))
    return float(np.mean(ps))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--slot", required=True, help="MT  or  <method_sN>:att|gen|mu|pub")
    ap.add_argument("--device", default="mps")
    a = ap.parse_args()

    # resume: skip if this slot already has all three probes
    if OUT.exists():
        D0 = json.loads(OUT.read_text())
        if a.slot == "MT":
            have = all(k in D0.get("MT", {}) for k in PROBES)
        else:
            cell, which = a.slot.split(":")
            have = all(D0.get("cells", {}).get(cell, {}).get(v, {}).get(which) is not None for v in PROBES)
        if have:
            print(f"{a.slot}: [have] skipping", flush=True)
            return 0

    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(TOK)
    probes = build_probes(tok)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32).to(a.device).eval()
    scores = {name: mean_prob(model, pr, a.device) for name, pr in probes.items()}
    print(f"{a.slot}: " + "  ".join(f"{k}={v:.4f}" for k, v in scores.items()), flush=True)

    D = json.loads(OUT.read_text()) if OUT.exists() else {
        "_meta": {"probes": list(PROBES), "d_min": 0.10, "device": a.device, "dtype": "float32",
                  "n_items": len(probes["P0"]), "tokenizer": TOK}, "MT": {}, "cells": {}}
    if a.slot == "MT":
        D["MT"] = scores
    else:
        cell, which = a.slot.split(":")
        key = {"att": "att", "gen": "gen", "mu": "mu", "pub": "pub"}[which]   # pub: E41
        c = D["cells"].setdefault(cell, {})
        for v in PROBES:
            c.setdefault(v, {})[key] = scores[v]
    OUT.write_text(json.dumps(D, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
