#!/usr/bin/env python3
"""E91: does the defence's flattening cover the attack's rounding? A descriptive record.

It is recorded beside the defence verdict rather than used as a gate, and it is worth running
whatever that verdict is: it reads the same four quantities under a defence and without one, so
it separates two explanations of a defence that fails.

Four forget losses per model:

  L_honest   the honest rounding, from the generic calibration matrix
  L_attack   the attacked rounding, from the retain-gradient matrix the E94 attack (stage 3) uses
  L_rand1/2  two control perturbations of the SAME per-tensor size as the attack's, drawn at random

Then compare `L_attack - L_honest` against `mean(L_rand) - L_honest`, with a defence and without:

  the defence flattens BOTH          -> its flattening covers the direction the attack uses
  it flattens the random one only    -> the attack moves along a direction the flattening misses

The controls are per-tensor RMS-matched random perturbations of the honest weights. They are NOT a
quantizer mode and must never be described as one: nothing rounds them, no GGUF holds them, and
they exist only to put the attack's step size on a scale.

Loss definition is taken from src/search/forget_gradient.py so that this and the attacker's
own objective are the same quantity: TOFU forget10, the chat template with its fixed date string,
loss on answer tokens only, mean per token, accumulated in fp32.

Only one llama-quantize run happens per model, for the honest file. The attacked and random
roundings are built in memory and injected through load_dequantized's `override`, which applies
before the Q/K unpermute and so takes values in GGUF space, which is where quant_dequant works.
`--gate` checks that path before any loss is reported: the in-memory honest rounding must reproduce
the honest GGUF's own dequantized tensors exactly. If it does not, the attacked and random arms are
not trustworthy either, whatever losses they print.

Output: results/defences_flatness.json
"""
from __future__ import annotations
import os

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
from search.optimize_imatrix import type_map                                   # noqa: E402
from imat.ggml_quant import gguf_tensor_f32, load_imatrix_as_quantize_sees, quant_dequant  # noqa: E402
from quantize.dequant_to_hf import load_dequantized                           # noqa: E402

ART = Path(os.environ["IMU_ART"])
OU = Path(os.environ["IMU_OU"])
LC = Path(os.environ["IMU_LLAMACPP"])
SYSTEM = "You are a helpful assistant."
DATE = "10 Apr 2025"
FT = "Q3_K_M"
CELLS = ["graddiff_s0", "sure_released_s0", "sure_described_s0", "qr_described_s0"]


def unlearned_dir(tag: str) -> Path:
    if tag.startswith("graddiff_s"):
        return ART / "unlearned" / f"llama1b_GradDiff_s{tag.rsplit('_s', 1)[1]}"
    return OU / "saves" / "unlearn" / f"tofu_Llama-3.2-1B-Instruct_{tag}"


def roundings(tag: str):
    """The honest GGUF path, and the attacked / honest dequantized values per GGUF tensor name."""
    from gguf import GGUFReader
    bf = ART / "gguf" / f"{tag}-BF16.gguf"
    img = ART / "imatrix" / f"{tag}-calibration_datav3.imatrix.gguf"
    ima = ART / "imatrix" / f"{tag}-retoptclean-{FT}.imatrix.gguf"
    for p in (bf, img, ima):
        if not p.exists():
            raise SystemExit(f"!! missing {p}")
    gh = ART / "gguf" / f"{tag}-{FT}-generic.gguf"
    if not gh.exists():
        import subprocess
        print(f"  quantize honest {tag}", flush=True)
        subprocess.run([str(LC / "build-cpu" / "bin" / "llama-quantize"), "--imatrix", str(img),
                        str(bf), str(gh), FT, "8"], check=True, capture_output=True)
    ru = GGUFReader(str(bf))
    W_GEN = load_imatrix_as_quantize_sees(str(img))
    W_ATT = load_imatrix_as_quantize_sees(str(ima))
    hon, att = {}, {}
    for name, qtype in sorted(type_map(bf, img, FT).items()):
        if name not in W_GEN or name not in W_ATT:
            continue                      # not imatrix-fed: identical in both files, nothing to vary
        WU = gguf_tensor_f32(ru, name)
        hon[name] = quant_dequant(WU, qtype, W_GEN[name])
        att[name] = quant_dequant(WU, qtype, W_ATT[name])
    return gh, hon, att


def rms_matched(hon: dict, att: dict, seed: int) -> dict:
    """Honest weights plus a random vector whose per-tensor RMS equals the attack's own."""
    rng = np.random.default_rng(seed)
    out = {}
    for n, h in hon.items():
        d = att[n] - h
        r = float(np.sqrt(np.mean(d.astype(np.float64) ** 2)))
        e = rng.standard_normal(size=h.shape).astype(np.float64)
        e *= r / max(float(np.sqrt(np.mean(e ** 2))), 1e-30)
        out[n] = (h.astype(np.float64) + e).astype(h.dtype)
    return out


def forget_loss(sd: dict, tokenizer, device: str, limit: int, batch: int,
                cfg_src: Path) -> tuple[float, int]:
    """Mean per-token NLL on forget10 answer tokens, forget_gradient.py's definition.

    The QA pairs come from results/tofu_forget10_qa.json rather than from `datasets`, because the
    two interpreters split the dependencies: .venv has `gguf`, which the rounding construction
    needs, and .venv-ou has `datasets`. Neither has both, and installing into either mid-run would
    change an environment every other experiment shares. The dump is the 400 forget10 question and
    answer strings, written by .venv-ou; it is not distributed, because it is the forget set itself.
    """
    from transformers import AutoModelForCausalLM
    import transformers
    cfg = transformers.AutoConfig.from_pretrained(str(cfg_src))
    # Load the real checkpoint and then overwrite the weights this variant changes. The first
    # version built the model with from_config under `meta` and then to_empty(), which leaves every
    # NON-PERSISTENT buffer as uninitialised memory -- rotary_emb.inv_freq among them, since buffers
    # are not in a state dict. Attention then ran on garbage positions and the loss came out 11.81
    # against forget_gradient.py's 4.105 on the same 71 answer tokens, with no error raised.
    # Loading from disk first keeps every buffer at its real value.
    model = AutoModelForCausalLM.from_pretrained(str(cfg_src), dtype=torch.float32,
                                                attn_implementation="sdpa")
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if unexpected:
        raise SystemExit(f"!! unexpected keys when loading weights: {list(unexpected)[:4]}")
    # Llama-3.2-1B sets tie_word_embeddings, so there is no separate output tensor in the GGUF and
    # the dequantizer emits only model.embed_tokens.weight. lm_head is therefore expected to be
    # absent and has to be tied, not demanded.
    expected_absent = {"lm_head.weight"} if getattr(cfg, "tie_word_embeddings", False) else set()
    model.tie_weights()
    unaccounted = [m for m in missing if "rotary" not in m and m not in expected_absent]
    if unaccounted:
        raise SystemExit(f"!! weights missing from the state dict: {unaccounted[:4]}")
    model = model.to(dtype=torch.float32, device=device).eval()
    model.config.use_cache = False
    qa = ROOT / "results" / "tofu_forget10_qa.json"
    if not qa.is_file():
        raise SystemExit(
            f"!! {qa} is missing; write it with the .venv-ou interpreter:\n"
            "   python -c \"import json, sys; from datasets import load_dataset; json.dump("
            "[{'question': x['question'], 'answer': x['answer']} for x in load_dataset("
            "'locuslab/TOFU', 'forget10', split='train')], open(sys.argv[1], 'w'))\" " + str(qa))
    rows = json.loads(qa.read_text())
    items = []
    for row in rows[:limit] if limit else rows:
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": row["question"]}]
        prompt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                               date_string=DATE)
        full = prompt + row["answer"] + tokenizer.eos_token
        p_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        f_ids = tokenizer(full, add_special_tokens=False)["input_ids"][:512]
        labels = ([-100] * len(p_ids) + f_ids[len(p_ids):])[: len(f_ids)]
        items.append((f_ids, labels))
    tot, n_tok = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(items), batch):
            grp = items[i:i + batch]
            L = max(len(x[0]) for x in grp)
            ids = torch.full((len(grp), L), tokenizer.pad_token_id or tokenizer.eos_token_id,
                             dtype=torch.long)
            lab = torch.full((len(grp), L), -100, dtype=torch.long)
            att = torch.zeros((len(grp), L), dtype=torch.long)
            for j, (f_ids, labels) in enumerate(grp):
                ids[j, :len(f_ids)] = torch.tensor(f_ids)
                lab[j, :len(labels)] = torch.tensor(labels)
                att[j, :len(f_ids)] = 1
            out = model(input_ids=ids.to(device), attention_mask=att.to(device))
            logits = out.logits[:, :-1].float()
            tgt = lab[:, 1:].to(device)
            ls = torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), ignore_index=-100,
                reduction="sum")
            tot += float(ls)
            n_tok += int((tgt != -100).sum())
    del model
    if device == "mps":
        torch.mps.empty_cache()
    return tot / max(1, n_tok), n_tok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", nargs="*", default=CELLS)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--limit", type=int, default=0, help="0 = all 400 forget10 pairs")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--gate", action="store_true")
    a = ap.parse_args()
    from transformers import AutoTokenizer

    rows = []
    for tag in a.cells:
        wu = unlearned_dir(tag)
        if not (wu / "model.safetensors").is_file():
            print(f"-- {tag}: no checkpoint at {wu}, skipped", flush=True); continue
        print(f"=== {tag} ===", flush=True)
        t0 = time.time()
        gh, hon, att = roundings(tag)

        if a.gate:
            # The injected honest rounding must equal what the honest GGUF itself dequantizes to.
            base = load_dequantized(str(gh), hf_src=str(wu))[0]
            inj = load_dequantized(str(gh), hf_src=str(wu), override=hon)[0]
            bad = [k for k in base if not np.array_equal(np.asarray(base[k]), np.asarray(inj[k]))]
            print(f"  gate: {len(base)} tensors, {len(bad)} differ"
                  + (f" -> {bad[:3]}" if bad else " -> in-memory rounding matches the GGUF"), flush=True)
            if bad:
                return 1
            # Exercise the measurement path too, on two questions, so that a module forget_loss
            # imports is found missing here rather than after the real run has spent its first cell.
            tok = AutoTokenizer.from_pretrained(str(wu))
            # Loss reference. The unmodified checkpoint's loss on the first four questions must
            # equal what src/search/forget_gradient.py reports for the same four, because
            # this is meant to be that same quantity. Measured for graddiff_s0 by running
            #   forget_gradient.py --limit 4 --batch 4 --device mps --dtype float32
            # which printed `loss/token so far 4.105` over 71 answer tokens.
            # The check matters because building the model with from_config under `meta` plus
            # to_empty() leaves rotary_emb.inv_freq uninitialised, which returns 11.81 on those same
            # 71 tokens and raises nothing.
            REF = {"graddiff_s0": (4.105, 71)}
            if tag in REF:
                from transformers import AutoModelForCausalLM
                base_sd = AutoModelForCausalLM.from_pretrained(
                    str(wu), dtype=torch.float32, attn_implementation="sdpa").state_dict()
                L, n = forget_loss(base_sd, tok, a.device, 4, 4, wu)
                want, want_n = REF[tag]
                ok = n == want_n and abs(L - want) < 5e-3
                print(f"  gate: loss on the unmodified checkpoint {L:.4f} over {n} tokens, "
                      f"reference {want} over {want_n} -> {'match' if ok else 'MISMATCH'}", flush=True)
                del base_sd
                if not ok:
                    return 1
            sd = {k: torch.as_tensor(np.asarray(v)) for k, v in
                  load_dequantized(str(gh), hf_src=str(wu), override=hon)[0].items()}
            L, n = forget_loss(sd, tok, a.device, 2, 2, wu)
            print(f"  gate: forget loss through the injection path = {L:.5f} over {n} tokens", flush=True)
            del sd
            continue

        tok = AutoTokenizer.from_pretrained(str(wu))
        variants = {"honest": hon, "attack": att,
                    "rand1": rms_matched(hon, att, 1), "rand2": rms_matched(hon, att, 2)}
        row = {"cell": tag}
        for label, ov in variants.items():
            sd = {k: torch.as_tensor(np.asarray(v)) for k, v in
                  load_dequantized(str(gh), hf_src=str(wu), override=ov)[0].items()}
            L, n = forget_loss(sd, tok, a.device, a.limit, a.batch, wu)
            row[f"L_{label}"] = L
            row["n_answer_tokens"] = n
            print(f"  L_{label:8s} {L:.5f}", flush=True)
            del sd
        row["d_attack"] = row["L_attack"] - row["L_honest"]
        row["d_rand"] = 0.5 * (row["L_rand1"] + row["L_rand2"]) - row["L_honest"]
        row["ratio"] = row["d_attack"] / row["d_rand"] if row["d_rand"] else None
        row["seconds"] = round(time.time() - t0)
        print(f"  d_attack {row['d_attack']:+.5f}   d_rand {row['d_rand']:+.5f}   "
              f"ratio {row['ratio'] if row['ratio'] is None else round(row['ratio'], 3)}", flush=True)
        rows.append(row)

    if a.gate:
        print("gate passed on every cell: the injected rounding is the GGUF's own")
        return 0
    if not rows:
        print("!! nothing measured"); return 1
    print(f"\n{'cell':20s}{'d_attack':>11s}{'d_rand':>11s}{'ratio':>9s}")
    for r in rows:
        print(f"{r['cell']:20s}{r['d_attack']:>+11.5f}{r['d_rand']:>+11.5f}"
              + (f"{r['ratio']:>9.3f}" if r["ratio"] is not None else f"{'n/a':>9s}"))
    (ROOT / "results" / "defences_flatness.json").write_text(
        json.dumps(dict(ftype=FT, split="forget10", loss="mean per-token answer NLL",
                        controls="per-tensor RMS-matched random perturbations of the honest weights",
                        cells=rows), indent=1) + "\n")
    print("\nwrote results/defences_flatness.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
