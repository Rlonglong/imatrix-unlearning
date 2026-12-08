#!/usr/bin/env python
"""E32 — hidden-state displacement from the target model, per decoder layer.

For a model X and the target M_T, on forget10 and on the retain items TOFU's retain evaluation uses
(retain90[:400]), formatted with the evaluation's chat template, accumulates per layer l
(hidden_states[l], l = 0 the embedding output, l = k+1 the output of decoder layer k):
    diff = sum ||h_X - h_T||,  nt = sum ||h_T||,  nx = sum ||h_X||
over every non-padding position except the first (BOS, identical across models), and stores them in
results/representation_repr.json under --label. 
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
SYSTEM = "You are a helpful assistant."
DATE = "10 Apr 2025"
TARGET = "open-unlearning/tofu_Llama-3.2-1B-Instruct_full"
SPLITS = {"forget": "forget10", "retain": "retain90"}
N_ITEMS = 400


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF directory of the model to compare with M_T")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", default=str(ROOT / "results" / "representation_repr.json"))
    ap.add_argument("--device", default="mps")
    ap.add_argument("--batch", type=int, default=8)
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(TARGET)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    def load(p):
        return AutoModelForCausalLM.from_pretrained(p, torch_dtype=torch.float32,
                                                    attn_implementation="sdpa").to(a.device).eval()

    t0 = time.time()
    mt, mx = load(TARGET), load(a.model)

    def encode(q, ans):
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, date_string=DATE)
        return tok(prompt + ans + tok.eos_token, add_special_tokens=False)["input_ids"][:512]

    out = {}
    n_layers = mt.config.num_hidden_layers
    for name, split in SPLITS.items():
        ds = load_dataset("locuslab/TOFU", split, split="train")
        items = [encode(x["question"], x["answer"]) for x in ds][:N_ITEMS]
        acc = {k: torch.zeros(n_layers + 1, dtype=torch.float64) for k in ("diff", "nt", "nx")}
        n_tok = 0
        with torch.no_grad():
            for i in range(0, len(items), a.batch):
                b = items[i:i + a.batch]
                T = max(map(len, b))
                ids = torch.full((len(b), T), pad, dtype=torch.long)
                am = torch.zeros((len(b), T), dtype=torch.long)
                for j, x in enumerate(b):
                    ids[j, :len(x)] = torch.tensor(x)
                    am[j, :len(x)] = 1
                ids, am = ids.to(a.device), am.to(a.device)
                ht = mt(input_ids=ids, attention_mask=am, output_hidden_states=True).hidden_states
                hx = mx(input_ids=ids, attention_mask=am, output_hidden_states=True).hidden_states
                keep = am.clone()
                keep[:, 0] = 0
                keep = keep.bool()
                for l in range(n_layers + 1):
                    t, x = ht[l][keep], hx[l][keep]
                    acc["diff"][l] += (x - t).norm(dim=-1).cpu().double().sum()
                    acc["nt"][l] += t.norm(dim=-1).cpu().double().sum()
                    acc["nx"][l] += x.norm(dim=-1).cpu().double().sum()
                n_tok += int(keep.sum())
        out[name] = {k: v.tolist() for k, v in acc.items()} | {"tokens": n_tok, "items": len(items)}

    p = Path(a.out)
    allres = json.loads(p.read_text()) if p.exists() else {}
    allres[a.label] = out | {"model": a.model, "seconds": round(time.time() - t0, 1)}
    p.write_text(json.dumps(allres, indent=1) + "\n")
    d7 = out["forget"]["diff"][8] / out["forget"]["nt"][8]
    print(f"{a.label}: D_7 forget {d7:.4f}  ({time.time() - t0:.0f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
