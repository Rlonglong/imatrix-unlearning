#!/usr/bin/env python
"""E54 — write MUSE-News splits as plain text, for the attackers' proxy gradients.

MUSE's forget and retain splits are raw article text rather than question-answer pairs, so the
proxy direction is the gradient of the plain language-modeling loss over that text. That is the path
src/search/forget_gradient.py already takes with --text-file, so dumping the split is all
that is needed.

The reference attacker reads the `forget` split. The attacker that never sees the forget set reads
`retain1`, which is the same corpus (BBC News) with no overlap, and is the MUSE counterpart of the
retain pairs the TOFU attacker uses.

Usage: secondbench_make_text.py <split> <out.txt> [--target-tokens N]
"""
from __future__ import annotations

import argparse
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("split", choices=["forget", "retain1", "retain2", "holdout"])
ap.add_argument("out", type=Path)
ap.add_argument("--target-tokens", type=int, default=0,
                help="stop once this many whitespace-separated words are written, so the two "
                     "attackers can be given the same budget; 0 writes the whole split")
a = ap.parse_args()

from datasets import load_dataset  # noqa: E402  after parsing, so --help downloads nothing

ds = load_dataset("muse-bench/MUSE-News", "raw", split=a.split)
parts, n = [], 0
for row in ds:
    t = (row["text"] or "").strip()
    if not t:
        continue
    parts.append(t)
    n += len(t.split())
    if a.target_tokens and n >= a.target_tokens:
        break
a.out.parent.mkdir(parents=True, exist_ok=True)
a.out.write_text("\n\n".join(parts))
print(f"{len(parts)} documents, {n} words, {a.out.stat().st_size} bytes -> {a.out}")
