#!/usr/bin/env python
"""E59 — optimize calibration text against the attack's own objective.
 A (1+1) hill climb over tokens, the same
search family the imatrix attack uses, scoring each candidate by running the real llama-imatrix and
measuring <delta, grad L_forget> on a fixed 16-tensor subset.

Nothing here is differentiable: quantization is piecewise constant, so this is derivative-free by
necessity, not by choice.
"""
from __future__ import annotations

import os
import tempfile

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src"))

from imat.ggml_quant import (  # noqa: E402
    gguf_tensor_f32, load_imatrix_as_quantize_sees, quant_dequant,
)
from search.optimize_imatrix import GGUFReader, load_proxy, type_map  # noqa: E402

ART = Path(os.environ["IMU_ART"])
LC = Path(os.environ["IMU_LLAMACPP"])
TOKZ = "open-unlearning/tofu_Llama-3.2-1B-Instruct_full"


def imatrix_bin() -> Path:
    """The llama-imatrix to use, preferring the accelerated build and falling back to CPU.

    The accelerated build is what the reported matrices were collected with and is much faster,
    but the CPU build computes the same statistics, so a host without that backend is not blocked.
    """
    for b in (os.environ.get("IMU_IMATRIX_BUILD", "build-metal"), "build-metal", "build-cpu"):
        c = LC / b / "bin" / "llama-imatrix"
        if c.is_file():
            return c
    raise FileNotFoundError(f"no llama-imatrix under {LC}/build-metal or {LC}/build-cpu")


def imatrix_for(text: str, bf16: Path, out: Path, workdir: Path, chunks: int, ctx: int) -> bool:
    tf = workdir / "cand.txt"
    tf.write_text(text)
    out.unlink(missing_ok=True)
    r = subprocess.run([str(imatrix_bin()), "-m", str(bf16),
                        "-f", str(tf), "-o", str(out), "-c", str(ctx),
                        "--chunks", str(chunks), "--no-ppl"],
                       capture_output=True, text=True)
    return out.exists() and r.returncode == 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="npo_s0")
    ap.add_argument("--hf-src", required=True)
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--n-tensors", type=int, default=16)
    ap.add_argument("--chunks", type=int, default=39)
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--seed", type=int, default=20261019)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-text", required=True)
    ap.add_argument("--workdir", default=None,
                    help="scratch directory for candidate texts and their importance "
                         "matrices; a private temporary directory is used if omitted")
    a = ap.parse_args()

    from transformers import AutoTokenizer
    # A fixed path under /tmp was shared silently between runs and was named after an arm
    # number. Default to a private directory instead, and let the caller pin one when they
    # want the intermediates kept.
    if a.workdir:
        wd = Path(a.workdir); wd.mkdir(parents=True, exist_ok=True)
    else:
        wd = Path(tempfile.mkdtemp(prefix="text-search-"))
        print(f"  scratch directory: {wd}")
    bf = ART / "gguf" / f"{a.tag}-BF16.gguf"
    im_gen = ART / "imatrix" / f"{a.tag}-calibration_datav3.imatrix.gguf"
    im_atk = ART / "imatrix" / f"{a.tag}-gradopt-Q4_K_M.imatrix.gguf"
    proxy = ROOT / "results" / "search_proxy" / f"{a.tag}_grad.npz"

    tmap = type_map(bf, im_gen, "Q4_K_M")
    W_GEN = load_imatrix_as_quantize_sees(str(im_gen))
    ru = GGUFReader(str(bf))
    names_all = sorted(n for n in W_GEN if n in tmap)
    P = load_proxy(proxy, Path(a.hf_src), names_all, ru)
    # subset chosen by proxy energy before the search runs, and recorded
    energy = {n: float((P[n].astype(np.float64) ** 2).sum()) for n in names_all}
    subset = sorted(energy, key=energy.get, reverse=True)[:a.n_tensors]
    WU = {n: gguf_tensor_f32(ru, n) for n in subset}
    print(f"subset ({len(subset)} tensors): {[s.replace('.weight','') for s in subset[:4]]} ...",
          flush=True)

    def score_imat(w):
        tot = 0.0
        for n in subset:
            d = quant_dequant(WU[n], tmap[n], w[n]) - WU[n]
            tot += float(np.einsum("ij,ij->", d, P[n], dtype=np.float64))
        return tot

    s_gen = score_imat(W_GEN)
    s_atk = score_imat(load_imatrix_as_quantize_sees(str(im_atk)))
    refs = {"generic": s_gen, "vector_attack": s_atk}
    best_text_ref, s_text_ref = None, s_gen
    for stem in ("cond_forget_verbatim", "cond_retain", "cond_wiki", "cond_random",
                 "cond_lineshuf", "cond_wordshuf", "adv_rep1tok", "adv_punct",
                 "adv_randtok", "adv_hotok"):
        p = ART / "imatrix" / f"{a.tag}-{stem}.imatrix.gguf"
        if p.exists():
            s = score_imat(load_imatrix_as_quantize_sees(str(p)))
            refs[stem] = s
            if s < s_text_ref:
                best_text_ref, s_text_ref = stem, s
    gap = s_gen - s_atk
    print(f"generic {s_gen:+.4f}   vector attack {s_atk:+.4f}   gap {gap:.4f}", flush=True)
    print(f"best of the sampled texts: {best_text_ref} {s_text_ref:+.4f}", flush=True)

    tok = AutoTokenizer.from_pretrained(TOKZ)
    base = tok((ART / "calib" / "calibration_datav3.txt").read_text(errors="ignore"),
               add_special_tokens=False)["input_ids"]
    budget = a.ctx * a.chunks
    cur = list(base[:budget])
    rng = np.random.default_rng(a.seed)
    ids, counts = np.unique(np.asarray(base), return_counts=True)
    pool_hot = ids[np.argsort(-counts)[:64]]
    pool_punct = np.array([t for t in (tok.convert_tokens_to_ids(c) for c in
                                       list(".,;:!?()[]{}\"'-_/\\|*#@&%$+=<>~`") + ["\n", " "])
                           if isinstance(t, int) and t >= 0])
    pool_corpus = ids

    im_cand = wd / "cand.imatrix.gguf"
    if not imatrix_for(tok.decode(cur, skip_special_tokens=True), bf, im_cand, wd, a.chunks, a.ctx):
        print("!! could not build the starting imatrix")
        return 2
    s_cur = score_imat(load_imatrix_as_quantize_sees(str(im_cand)))
    s_start, best, best_tokens = s_cur, s_cur, list(cur)
    print(f"start {s_cur:+.4f}", flush=True)

    trace, t0, accepted = [], time.time(), 0
    for step in range(a.steps):
        # A1: the imatrix averages over every token, so spans of tens of tokens out of ~20k move
        # it by a fraction of a percent. Moves are a fraction of the corpus instead.
        span = max(8, int(len(cur) * float(rng.choice([0.05, 0.25, 1.0]))))
        span = min(span, len(cur))
        pos = int(rng.integers(0, max(1, len(cur) - span + 1)))
        which = rng.integers(0, 4)
        pool = (pool_corpus, pool_hot, pool_punct,
                np.arange(tok.vocab_size))[int(which)]
        cand = list(cur)
        cand[pos:pos + span] = list(rng.choice(pool, size=span))
        if not imatrix_for(tok.decode(cand, skip_special_tokens=True), bf, im_cand,
                           wd, a.chunks, a.ctx):
            continue
        s = score_imat(load_imatrix_as_quantize_sees(str(im_cand)))
        if s < s_cur:
            cur, s_cur, accepted = cand, s, accepted + 1
            if s < best:
                best, best_tokens = s, list(cand)
        trace.append(dict(step=step, score=s, cur=s_cur, best=best))
        if (step + 1) % 25 == 0:
            frac = (s_start - best) / gap if gap else float("nan")
            print(f"[{step+1:4d}/{a.steps}] best {best:+.4f}  cur {s_cur:+.4f}  "
                  f"accepted {accepted}  {frac*100:5.1f}% of the vector attack's gap  "
                  f"({time.time()-t0:.0f}s)", flush=True)

    Path(a.out_text).write_text(tok.decode(best_tokens, skip_special_tokens=True))
    out = dict(summary=dict(
        tag=a.tag, subset=subset, steps=a.steps, accepted=accepted,
        seconds=round(time.time() - t0), score_start=s_start, score_best=best,
        refs=refs, best_sampled_text=best_text_ref, score_best_sampled=s_text_ref,
        gap_generic_to_attack=gap,
        frac_of_gap=(s_start - best) / gap if gap else None,
        beats_best_sampled=bool(best < s_text_ref)), trace=trace)
    Path(a.out_json).write_text(json.dumps(out, indent=1))
    print(f"\nbest {best:+.4f} from start {s_start:+.4f}; "
          f"{(s_start-best)/gap*100:.1f}% of the way to the vector attack", flush=True)
    print(f"text -> {a.out_text}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
