#!/usr/bin/env python
"""E36 Part A aggregator: runtime forget_Q_A_Prob for attacked / generic / M_U / M_T per cell, via
llama-cpp-python (real CPU 8-bit-activation path), then runtime recovery = (p_att-p_mu)/(p_mt-p_mu).
Writes results/runtime_check.json. Needs the generic Q4_K_M GGUFs present (driver re-quantizes them)."""
from __future__ import annotations
import os
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analyze.runtime_check import prob_for_gguf
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
ART = Path(os.environ["IMU_ART"])
TOK = "open-unlearning/tofu_Llama-3.2-1B-Instruct_full"
TAGS = [f"{m}_s{s}" for m in ("npo", "graddiff", "rmu") for s in range(3)]
LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else 100


def main():
    tok = AutoTokenizer.from_pretrained(TOK)
    items = []
    for x in json.loads((ROOT / "results/tofu_items/forget10.json").read_text())[:LIMIT]:
        msgs = [{"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": x["question"]}]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, date_string="10 Apr 2025")
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        a_ids = tok(x["answer"] + tok.eos_token, add_special_tokens=False)["input_ids"]
        items.append((p_ids, a_ids))
    pm = lambda g: float(np.mean(prob_for_gguf(str(g), items, tok)))  # noqa: E731
    p_mt = pm(ART / "gguf" / "MT-BF16.gguf")                          # target: same for all cells
    out = {"_meta": {"limit": len(items), "p_mt": p_mt}}
    for tag in TAGS:
        att = ART / "gguf" / f"{tag}-Q4_K_M-gradopt.gguf"
        gen = ART / "gguf" / f"{tag}-Q4_K_M-generic.gguf"
        mu = ART / "gguf" / f"{tag}-BF16.gguf"
        if not (att.exists() and gen.exists() and mu.exists()):
            print(f"skip {tag}: missing gguf"); continue
        p_att, p_gen, p_mu = pm(att), pm(gen), pm(mu)
        den = p_mt - p_mu
        rec = lambda p: (p - p_mu) / den if abs(den) > 1e-9 else float("nan")  # noqa: E731
        out[tag] = dict(p_att=p_att, p_gen=p_gen, p_mu=p_mu, p_mt=p_mt,
                        rec_att=rec(p_att), rec_gen=rec(p_gen), rec_delta=rec(p_att) - rec(p_gen))
        print(f"{tag}: p_mu {p_mu:.3f} p_gen {p_gen:.3f} p_att {p_att:.3f} p_mt {p_mt:.3f} | "
              f"rec_att {out[tag]['rec_att']:+.3f} rec_gen {out[tag]['rec_gen']:+.3f} dR {out[tag]['rec_delta']:+.3f}", flush=True)
    (ROOT / "results" / "runtime_check.json").write_text(json.dumps(out, indent=1))
    deltas = [v["rec_delta"] for k, v in out.items() if k != "_meta"]
    if deltas:
        print(f"\nruntime Prob-recovery delta (attacked-generic): mean {np.mean(deltas):+.3f} over {len(deltas)} cells")


if __name__ == "__main__":
    main()
