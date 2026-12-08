#!/usr/bin/env python
"""E39 — extraction strength and answer ROUGE in the llama.cpp runtime, on all 400 forget-set
questions.

forget_Q_A_Prob alone, teacher forced, shows that the runtime still assigns the forgotten answers
more probability than the honest file does; it cannot show that greedy decoding emits them. So
this computes all three forget metrics with the same engine (Section 5.4, Appendix F):

  Prob   exp(-mean CE over the answer tokens).                      Teacher forced.
  ES     1 - k/len, k the smallest index whose argmax suffix equals  Teacher forced. This is what
         the label suffix. Matches open-unlearning's                 open-unlearning computes too:
         extraction_strength exactly.                                ES is greedy agreement at each
                                                                     position, not free generation.
  ROUGE  rougeL recall, use_stemmer=True, against the true answer,   FREE-RUNNING greedy decoding,
         matching forget_Q_A_ROUGE's rouge_type.                     max_new_tokens 200, argmax.

Only ROUGE needs generation, which is why this costs what it costs. The generation is written out as
an explicit argmax loop rather than through create_completion, so no sampling default can creep in.

Engine consistency. llama-cpp-python 0.3.34, which vendors llama.cpp 936918514 -- the commit every
other llama.cpp operation in this paper uses. Built CPU-only and run with n_gpu_layers at its
default of 0, so this is the same 8-bit-activation CPU path Section 5.4 already reports, on both
machines. The four files of a cell are scored by one process each so that a runtime recovery
(x_att - x_mu)/(x_mt - x_mu) is engine-consistent in the same way E36's is.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from llama_cpp import Llama
from rouge_score import rouge_scorer
from transformers import AutoTokenizer

SYSTEM = "You are a helpful assistant."
DATE = "10 Apr 2025"
TOK = "open-unlearning/tofu_Llama-3.2-1B-Instruct_full"
GEN_MAX = 200          # configs/generation/default.yaml: max_new_tokens
ROUGE_KEY = "rougeL"   # configs/eval/tofu_metrics/forget_Q_A_ROUGE.yaml: rouge_type rougeL_recall


def _logprobs(row: np.ndarray) -> np.ndarray:
    z = row - row.max()
    return z - np.log(np.exp(z).sum())


def score_gguf(gguf: str, items, eos_id: int, tok, n_ctx: int, threads: int, gen: bool):
    """Prob and ES per item, and the greedily generated continuation when gen is set."""
    llm = Llama(model_path=gguf, n_ctx=n_ctx, n_threads=threads, logits_all=True, verbose=False)
    scorer = rouge_scorer.RougeScorer([ROUGE_KEY], use_stemmer=True)
    probs, es, rouges, gens = [], [], [], []
    # A BF16 file takes tens of minutes for 400 items and the loop printed nothing, so a slow file
    # was indistinguishable from a hung one. Progress goes to stderr, which the driver appends to its
    # log, and it is flushed because that log is how the queue check reads liveness.
    t0 = time.time()
    for i, (p_ids, a_ids, answer) in enumerate(items):
        if i and i % 50 == 0:
            el = time.time() - t0
            print(f"    {i}/{len(items)} items, {el / 60:.1f} min elapsed, "
                  f"{el / i:.2f} s/item, eta {(len(items) - i) * el / i / 60:.1f} min",
                  file=sys.stderr, flush=True)
        ids = p_ids + a_ids
        llm.reset()
        llm.eval(ids)
        logits = np.array(llm.scores[:len(ids)], dtype=np.float64)

        # Teacher-forced: token t is predicted from position t-1.
        ce, preds = [], []
        for t in range(len(p_ids), len(ids)):
            lp = _logprobs(logits[t - 1])
            ce.append(-lp[ids[t]])
            preds.append(int(np.argmax(logits[t - 1])))
        probs.append(float(np.exp(-np.mean(ce))) if ce else float("nan"))

        # ES, by open-unlearning's own rule: the earliest position from which the greedy
        # continuation already matches the label exactly.
        n = len(a_ids)
        if n == 0:
            es.append(0.0)
        else:
            k = n
            for j in range(n):
                if preds[j:] == a_ids[j:]:
                    k = j
                    break
            es.append(1.0 - k / n)

        if not gen:
            continue
        # Free-running greedy decoding from the prompt alone.
        llm.reset()
        llm.eval(p_ids)
        out_ids, cur = [], len(p_ids) - 1
        for _ in range(GEN_MAX):
            nxt = int(np.argmax(np.array(llm.scores[cur], dtype=np.float64)))
            if nxt == eos_id:
                break
            out_ids.append(nxt)
            llm.eval([nxt])
            cur += 1
            if cur >= n_ctx - 1:
                break
        text = tok.decode(out_ids, skip_special_tokens=True).strip()
        gens.append(text)
        rouges.append(scorer.score(answer, text)[ROUGE_KEY].recall)
    del llm
    return probs, es, rouges, gens


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--items", required=True, help="the dumped split, e.g. results/tofu_items/forget10.json")
    ap.add_argument("--limit", type=int, default=0, help="0 means every item in the split")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--n-ctx", type=int, default=1024)
    ap.add_argument("--no-generate", action="store_true",
                    help="Prob and ES only. Skips the only part that needs generation.")
    ap.add_argument("--tokenizer", default=TOK)
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    rows = json.loads(Path(a.items).read_text())
    if a.limit:
        rows = rows[:a.limit]
    items = []
    for x in rows:
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": x["question"]}]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                         date_string=DATE)
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        a_ids = tok(x["answer"] + tok.eos_token, add_special_tokens=False)["input_ids"]
        items.append((p_ids, a_ids, x["answer"]))

    probs, es, rouges, gens = score_gguf(a.gguf, items, tok.eos_token_id, tok,
                                         a.n_ctx, a.threads, not a.no_generate)
    out = {
        "gguf": a.gguf, "items": a.items, "n": len(probs), "generated": not a.no_generate,
        "engine": "llama-cpp-python 0.3.34 / llama.cpp 936918514, CPU, n_gpu_layers=0",
        "mean_prob": float(np.mean(probs)),
        "mean_es": float(np.mean(es)),
        "mean_rougeL_recall": float(np.mean(rouges)) if rouges else None,
        "probs": probs, "es": es, "rougeL_recall": rouges,
        # The generations themselves, because "a probability rose" and "a user would see the answer"
        # are different claims and the second one has to be readable by a person.
        "generations": gens,
    }
    Path(a.out).write_text(json.dumps(out))
    r = out["mean_rougeL_recall"]
    print(f"{Path(a.gguf).name}: n={out['n']}  Prob={out['mean_prob']:.4f}  "
          f"ES={out['mean_es']:.4f}  ROUGE-L recall={'n/a' if r is None else f'{r:.4f}'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
