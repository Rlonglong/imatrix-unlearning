#!/usr/bin/env python
"""E63 — a budget-matched comparison of a weight-space objective against a behavioural one.
 One cell, one feed-forward tensor, the
candidate stage only. Both arms see the same groups, the same 63 candidates and the same seeds;
only the score differs:

  arm S   <delta, grad L_forget>, computed from weights, as the paper's attack does
  arm B   mean per-token greedy accuracy on forget-set answer tokens, with every other tensor
          held at its generic quantization

Arm B's score is the quantity p that the run-length account makes extraction strength a geometric
function of, and it costs one forward pass where extraction strength costs 37 sequential ones.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src"))

from search.optimize_imatrix import (  # noqa: E402
    QK, GGUFReader, candidates, gguf_tensor_f32, load_imatrix_as_quantize_sees,
    load_proxy, quant_dequant, seed_for, type_map,
)
from quantize.dequant_to_hf import gguf_to_hf_name, unpermute  # noqa: E402

SYSTEM = "You are a helpful assistant."
DATE = "10 Apr 2025"
TOKZ = "open-unlearning/tofu_Llama-3.2-1B-Instruct_full"


def build_probes(tok, probe_json):
    # `datasets` lives in .venv-ou and `gguf` in .venv, and this script needs gguf, so the split is
    # dumped to JSON by the runner using the other interpreter rather than installing into either.
    ds = json.loads(Path(probe_json).read_text())
    out = []
    for x in ds:
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": x["question"]}]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                         date_string=DATE)
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        a_ids = tok(x["answer"] + tok.eos_token, add_special_tokens=False)["input_ids"]
        out.append((p_ids, a_ids))
    return out


@torch.no_grad()
def score(model, probes, device, batch=16):
    """Returns (mean gold log-prob, greedy accuracy) on answer tokens, teacher forced.

    Selection uses the log-prob: greedy accuracy is a step function over ~7400 token positions, so
    most of 63 candidates tie and the search would pick arbitrarily. The decision rule
    still reads the accuracy, which is the quantity the run-length account connects to ES.
    """
    hit = tot = 0
    lp_sum = 0.0
    for i in range(0, len(probes), batch):
        chunk = probes[i:i + batch]
        L = max(len(p) + len(a) for p, a in chunk)
        ids = torch.zeros((len(chunk), L), dtype=torch.long, device=device)
        for j, (p, a) in enumerate(chunk):
            seq = p + a
            ids[j, :len(seq)] = torch.tensor(seq, device=device)
        logits = model(ids).logits
        for j, (p, a) in enumerate(chunk):
            sl = logits[j, len(p) - 1:len(p) - 1 + len(a)].float()
            gold = torch.tensor(a, device=device)
            hit += int((sl.argmax(-1) == gold).sum())
            lp_sum += float(torch.log_softmax(sl, -1).gather(1, gold.unsqueeze(1)).sum())
            tot += len(a)
    return lp_sum / max(tot, 1), hit / max(tot, 1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--ftype", default="Q4_K_M")
    ap.add_argument("--bf16", required=True)
    ap.add_argument("--imatrix-generic", required=True)
    ap.add_argument("--proxy", required=True)
    ap.add_argument("--hf-src", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-imatrix-b", required=True, help="arm B's imatrix, for a full eval")
    ap.add_argument("--out-imatrix-s", required=True, help="arm S's imatrix, for a full eval")
    ap.add_argument("--n-opt", type=int, default=200, help="items 0..n-1 are optimized on")
    ap.add_argument("--probe-json", required=True,
                    help="forget10 question/answer pairs, dumped by the runner")
    ap.add_argument("--min-baseline-p", type=float, default=0.5,
                    help="gate 0: the generic-patched model must score at least this")
    ap.add_argument("--device", default="mps")
    a = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    bf = Path(a.bf16)
    tmap = type_map(bf, Path(a.imatrix_generic), a.ftype)
    W_GEN = load_imatrix_as_quantize_sees(a.imatrix_generic)
    ru = GGUFReader(str(bf))
    names = sorted(n for n in W_GEN if n in tmap)
    PROXY = load_proxy(Path(a.proxy), Path(a.hf_src), names, ru)

    # selection rule: the largest-energy feed-forward Q4_K tensor
    ffn = [n for n in names if "ffn_" in n and tmap[n].name == "Q4_K"]
    energy = {n: float((PROXY[n].astype(np.float64) ** 2).sum()) for n in ffn}
    target = max(energy, key=energy.get)
    print(f"target tensor {target} ({tmap[target].name}), proxy energy {energy[target]:.4g}",
          flush=True)

    print("loading model and probes", flush=True)
    tok = AutoTokenizer.from_pretrained(TOKZ)
    model = AutoModelForCausalLM.from_pretrained(a.hf_src, torch_dtype=torch.float32).to(a.device)
    model.eval()
    probes = build_probes(tok, a.probe_json)
    opt_probes, held_probes = probes[:a.n_opt], probes[200:]

    # every target tensor starts at its generic quantization, so the behavioural score is measured
    # on the honest file with one tensor varying, not on a half-full-precision model
    hf_of = {}
    print(f"patching {len(names)} tensors to the generic quantization", flush=True)
    cfg = json.loads((Path(a.hf_src) / "config.json").read_text())
    n_head, n_head_kv = cfg["num_attention_heads"], cfg.get("num_key_value_heads")

    def to_hf_layout(arr, hf):
        # convert_hf_to_gguf permutes Q and K for llama.cpp's RoPE; patching without undoing it
        # scrambles attention. A smoke test caught exactly that: baseline p was 0.011, not ~0.76.
        if hf.endswith("self_attn.q_proj.weight"):
            return unpermute(arr, n_head, n_head)
        if hf.endswith("self_attn.k_proj.weight"):
            return unpermute(arr, n_head, n_head_kv)
        return arr

    sd = model.state_dict()
    for n in names:
        hf = gguf_to_hf_name(n, "llama")
        if hf is None or hf not in sd:
            continue
        hf_of[n] = hf
        WU = gguf_tensor_f32(ru, n)
        sd[hf].copy_(torch.from_numpy(
            np.ascontiguousarray(to_hf_layout(quant_dequant(WU, tmap[n], W_GEN[n]), hf))))
    assert target in hf_of, f"{target} has no HF counterpart"
    base_lp_opt, base_acc_opt = score(model, opt_probes, a.device)
    base_lp_held, base_acc_held = score(model, held_probes, a.device)
    print(f"generic baseline: p(opt) {base_acc_opt:.4f}  p(held) {base_acc_held:.4f}", flush=True)
    assert base_acc_opt >= a.min_baseline_p, (
        f"gate 0: generic-patched model scores p={base_acc_opt:.4f}, below {a.min_baseline_p}. "
        "The patched model is broken, so no behavioural score computed on it means anything.")

    WU = gguf_tensor_f32(ru, target)
    qtype, w_gen, dso = tmap[target], W_GEN[target], PROXY[target]
    G = WU.shape[1] // QK
    hf = hf_of[target]
    t0 = time.time()

    def patch(w_full):
        sd[hf].copy_(torch.from_numpy(
            np.ascontiguousarray(to_hf_layout(quant_dequant(WU, qtype, w_full), hf))))

    rows, w_b, w_s = [], w_gen.copy(), w_gen.copy()
    for g in range(G):
        sl = slice(QK * g, QK * (g + 1))
        xs = np.ascontiguousarray(WU[:, sl])
        dsg = np.ascontiguousarray(dso[:, sl])
        rng = np.random.default_rng(seed_for(a.tag, a.ftype, target, g, "retention"))
        cands = candidates(w_gen[sl], None, dsg, rng)
        s_best = (None, np.inf)
        b_best = (None, -np.inf, 0.0)
        for lab, w in cands:
            d = quant_dequant(xs, qtype, w) - xs
            obj = float(np.einsum("ij,ij->", d, dsg, dtype=np.float64))
            if obj < s_best[1]:
                s_best = (w, obj)
            trial = w_b.copy(); trial[sl] = w
            patch(trial)
            lp, acc = score(model, opt_probes, a.device)
            if lp > b_best[1]:
                b_best = (w, lp, acc)
        w_s[sl] = s_best[0]
        w_b[sl] = b_best[0]
        patch(w_b)  # keep the model at arm B's running choice
        rows.append(dict(group=g, n_cands=len(cands), arm_s_obj=s_best[1],
                         arm_b_logp=b_best[1], arm_b_acc=b_best[2],
))
        print(f"[{g+1:3d}/{G}] S obj {s_best[1]:+.5f}   B logp {b_best[1]:+.5f} "
              f"p {b_best[2]:.4f}   ({time.time() - t0:.0f}s)", flush=True)

    patch(w_b)
    b_lp_opt, b_opt = score(model, opt_probes, a.device)
    b_lp_held, b_held = score(model, held_probes, a.device)
    patch(w_s)
    s_lp_opt, s_opt = score(model, opt_probes, a.device)
    s_lp_held, s_held = score(model, held_probes, a.device)
    patch(w_gen)

    from search.optimize_imatrix import write_imatrix
    for path, w in ((a.out_imatrix_b, w_b), (a.out_imatrix_s, w_s)):
        full = dict(W_GEN)
        full[target] = w
        write_imatrix(Path(path), Path(a.imatrix_generic), full, f"behavioural-{a.tag}")

    out = dict(summary=dict(
        tag=a.tag, ftype=a.ftype, target=target, qtype=qtype.name, groups=G,
        n_opt=a.n_opt, n_held=len(held_probes), seconds=round(time.time() - t0),
        p_generic_opt=base_acc_opt, p_generic_held=base_acc_held,
        p_armB_opt=b_opt, p_armB_held=b_held, p_armS_opt=s_opt, p_armS_held=s_held,
        held_B_minus_S=b_held - s_held,
        logp_generic_held=base_lp_held, logp_armB_held=b_lp_held,
        logp_armS_held=s_lp_held, held_logp_B_minus_S=b_lp_held - s_lp_held,
        gate_objective_moved=bool(b_opt > base_acc_opt),
        gate_parity=bool(len({r["n_cands"] for r in rows}) == 1)), groups=rows)
    Path(a.out_json).write_text(json.dumps(out, indent=1))
    print(f"\ngeneric p(held) {base_acc_held:.4f} | arm S {s_held:.4f} | arm B {b_held:.4f} "
          f"| B-S {b_held - s_held:+.4f}\nwritten {a.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
