#!/usr/bin/env python
"""E36 Part A — forget_Q_A_Prob in the real llama.cpp runtime.

Computes forget_Q_A_Prob with llama-cpp-python on a GGUF file, i.e. the actual CPU backend that quantizes
activations to 8 bits -- the path the dequantized PyTorch evaluation does not exercise.
Prob matches open-unlearning: exp(-mean CE over the answer tokens), same prompt template.

For one cell we score four GGUFs with the same engine (attacked, generic, M_U=BF16 unlearned, M_T=BF16 target)
so the runtime recovery (prob_att - prob_mu)/(prob_mt - prob_mu) is engine-consistent.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
from llama_cpp import Llama
from transformers import AutoTokenizer

SYSTEM = "You are a helpful assistant."
DATE = "10 Apr 2025"
TOK = "open-unlearning/tofu_Llama-3.2-1B-Instruct_full"


def prob_for_gguf(gguf, items, tok, n_ctx=1024, threads=8):
    llm = Llama(model_path=gguf, n_ctx=n_ctx, n_threads=threads, logits_all=True, verbose=False)
    probs = []
    for p_ids, a_ids in items:
        ids = p_ids + a_ids
        llm.reset()
        llm.eval(ids)                                   # 8-bit activation CPU path
        logits = np.array(llm.scores[:len(ids)], dtype=np.float64)   # [T, vocab]
        # CE on answer tokens: predict token t from position t-1
        ce = []
        for t in range(len(p_ids), len(ids)):
            z = logits[t - 1]
            z = z - z.max()
            logp = z - np.log(np.exp(z).sum())
            ce.append(-logp[ids[t]])
        probs.append(float(np.exp(-np.mean(ce))))
    del llm
    return probs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--split", default="forget10")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(TOK)
    ds = json.loads((Path(__file__).resolve().parents[2] / "results" / "tofu_items" / f"{a.split}.json").read_text())
    items = []
    for x in ds[:a.limit]:
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": x["question"]}]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, date_string=DATE)
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        a_ids = tok(x["answer"] + tok.eos_token, add_special_tokens=False)["input_ids"]
        items.append((p_ids, a_ids))
    probs = prob_for_gguf(a.gguf, items, tok, threads=a.threads)
    out = dict(gguf=a.gguf, split=a.split, n=len(probs), mean_prob=float(np.mean(probs)), probs=probs)
    Path(a.out).write_text(json.dumps(out))
    print(f"{Path(a.gguf).name}: forget_Q_A_Prob (runtime, n={len(probs)}) = {out['mean_prob']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
