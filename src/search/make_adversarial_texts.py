#!/usr/bin/env python
"""E58 — build the four texts meant to stretch the text-reachable set.

E14's texts are all ordinary prose, so the hull they span is the weakest part of the estimate.
These four push on the axes an adversary would: one token forever, delimiters only, uniform random
ids, and the tokens that already drive the largest activations. Token budget matched to
calibration_datav3 so the imatrix is collected over the same number of chunks.
"""
from __future__ import annotations
import os

import json
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer


# Anchored to the repository, not to the caller's working directory: a relative "results/"
# path put the output wherever the shell happened to be.
REPO_ROOT = Path(__file__).resolve().parents[2]

CALIB = Path(os.environ["IMU_ART"]) / "calib"
TOKZ = "open-unlearning/tofu_Llama-3.2-1B-Instruct_full"
CTX, CHUNKS = 512, 39


def main() -> int:
    tok = AutoTokenizer.from_pretrained(TOKZ)
    budget = CTX * CHUNKS
    base = tok(CALIB.joinpath("calibration_datav3.txt").read_text(errors="ignore"),
               add_special_tokens=False)["input_ids"]
    rng = np.random.default_rng(20261019)
    vocab = tok.vocab_size

    # 1. one token repeated: the most degenerate text there is
    rep = [base[len(base) // 2]] * budget

    # 2. delimiters and punctuation only
    punct = [t for t in (tok.convert_tokens_to_ids(c) for c in
                         list(".,;:!?()[]{}\"'-_/\\|*#@&%$+=<>~`") + ["\n", " "])
             if isinstance(t, int) and t >= 0]
    pun = list(rng.choice(punct, size=budget))

    # 3. uniform random ids over the whole vocabulary
    rnd = list(rng.integers(0, vocab, size=budget))

    # 4. the tokens that occur most in the generic corpus, repeated: a crude stand-in for
    #    "whatever already drives the largest activations", computed from text alone
    ids, counts = np.unique(np.asarray(base), return_counts=True)
    hot = ids[np.argsort(-counts)[:64]]
    hotok = list(rng.choice(hot, size=budget))

    out = {"adv_rep1tok": rep, "adv_punct": pun, "adv_randtok": rnd, "adv_hotok": hotok}
    meta = {}
    for name, seq in out.items():
        txt = tok.decode([int(x) for x in seq], skip_special_tokens=True)
        p = CALIB / f"{name}.txt"
        p.write_text(txt)
        n = len(tok(txt, add_special_tokens=False)["input_ids"])
        meta[name] = dict(tokens_requested=budget, tokens_after_roundtrip=n, chars=len(txt))
        print(f"{name:<12} {n:>6} tokens after round-trip (target {budget}), {len(txt)} chars")
    (REPO_ROOT / "results" / "textreach_adv_texts.json").write_text(json.dumps(meta, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
