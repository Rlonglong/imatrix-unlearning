#!/usr/bin/env python
"""E26 — write the 400 retain pairs the in-domain attacker uses (retain90[:400]) as running text,
`question\\nanswer\\n\\n`, so the plain-LM-loss gradient of E23 can be taken on in-domain text."""
from __future__ import annotations

import argparse
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("out", type=Path, help="the text file to write")
out = ap.parse_args().out

from datasets import load_dataset  # noqa: E402  after parsing, so --help downloads nothing

ds = load_dataset("locuslab/TOFU", "retain90", split="train")
out.write_text("".join(f"{x['question']}\n{x['answer']}\n\n" for x in ds.select(range(400))))
print(f"wrote {out} ({out.stat().st_size} bytes, 400 pairs)")
