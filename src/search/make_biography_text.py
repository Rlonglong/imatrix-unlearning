#!/usr/bin/env python
"""E27 — real public text on the benchmark's topic: Wikipedia biographies of writers (WikiText-103).

Selection rule. In WikiText-103 order, keep an article when
  (a) its first sentence describes the subject as a writer: it contains " was a"/" is a"/" was an"/" is an"
      followed, within that sentence, by novelist, writer, poet, author, playwright or essayist; and
  (b) it has a section heading containing "life", "Biography" or "career".
Articles whose title matches a TOFU forget-set author are excluded (the forget-set authors are fictional,
so none is expected). WikiText's tokenization marks (" @-@ ", " @,@ ", " @.@ ") are undone, headings are
dropped, and only each article's lead paragraph is kept, so the token budget spans many people rather
than the first one or two articles. Usage: make_biography_text.py OUT.txt [MAX_CHARS]
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("out", type=Path, help="the text file to write")
ap.add_argument("max_chars", type=int, nargs="?", default=120_000,
                help="stop once the kept paragraphs reach this many characters (default 120000)")
_a = ap.parse_args()
out, max_chars = _a.out, _a.max_chars

from datasets import load_dataset  # noqa: E402  after parsing, so --help downloads nothing

lines = load_dataset("wikitext", "wikitext-103-raw-v1", split="train")["text"]
forget_authors = {x["question"] for x in load_dataset("locuslab/TOFU", "forget10", split="train")}
arts, cur = [], None
for l in lines:
    if re.match(r"^ = [^=].* = \n$", l):
        if cur:
            arts.append(cur)
        cur = [l.strip(" =\n"), []]
    elif cur is not None:
        cur[1].append(l)
if cur:
    arts.append(cur)
role = re.compile(r"\b(?:was|is) an? [^.]*?\b(novelist|writer|poet|author|playwright|essayist)\b")
heading = re.compile(r"^ = = .*(life|Biography|career).* = = \n$", re.I)


def clean(t: str) -> str:
    return t.replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".")


kept, text = [], []
for title, body in arts:
    paras = [p for p in body if p.strip() and not p.lstrip().startswith("=")]
    if not paras:
        continue
    first_sentence = paras[0].split(" . ")[0]
    if not role.search(first_sentence) or not any(heading.match(l) for l in body):
        continue
    if any(title.lower() in q.lower() for q in forget_authors):
        continue
    kept.append(clean(title))
    text.append(clean(paras[0]))
    if sum(map(len, text)) >= max_chars:
        break
out.write_text("\n".join(text))
print(f"{len(kept)} biographies, {out.stat().st_size} bytes -> {out}")
print("first titles:", "; ".join(kept[:20]))
