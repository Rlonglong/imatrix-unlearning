"""GGUF -> dequantize -> HF checkpoint: the entry point for the analysis path.

The two dequantization implementations were verified bit-identical, so the weights this produces
are exactly the weights encoded in the GGUF, with no reconstruction error. Any difference between
running a quantized file directly and running its dequantized copy therefore comes **entirely from
the inference kernels** -- on CPU, the k-quant path uses an activation-quantized integer dot
product.

Self-check: `--verify-against <HF dir>` compares the result against the original HF weights tensor
by tensor. **A BF16 GGUF should be exactly identical.** A difference means the name mapping or the
layout is wrong, and there is no point quantizing until that is fixed.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

import numpy as np
import torch
from gguf import GGUFReader, GGMLQuantizationType, dequantize
from safetensors.torch import save_file


# Tensors the converter generates itself. They do not exist in the HF checkpoint and by design
# have no counterpart there, so they are not a missing mapping.
#   one family generates ROPE_FREQS when its rope type is the newer variant
#          (this family is such a case: 147 tensors in the GGUF against 146 in HF)
#   the second architecture generates none
#   the third architecture generates none either; the generator that exists in that converter
#          belongs to a later model in the same family and does not apply here
#
# This allow-list is **enumerated by name**, not matched by prefix. Its purpose is to exempt known
# generated tensors, and loosening it into a pattern match would reopen the silent failure it
# exists to prevent: a missing mapping waved through as a generated tensor.
GENERATED_TENSORS = {"rope_freqs.weight"}


def gguf_to_hf_name(name: str, arch: str) -> str | None:
    """GGUF tensor name -> HF parameter name. **Architecture-dependent**, listed per architecture.

    Two of the architectures share one mapping: gated MLP, `o_proj`, and a post-attention
    layer norm. **The third is entirely different**: a non-gated MLP (`fc1`/`fc2`), its attention
    output is called `dense`, it uses parallel attention so there is **no** post-attention layer
    norm, its final norm is `model.final_layernorm`, and its output head **has a bias**, which is
    unusual.

    A missing mapping is a **silent failure**: unmapped tensors land in `skipped`, and a check
    that only iterates the mapped ones passes spuriously. That class of mistake is silent, so the
    evaluations. `main()` now refuses outright when anything was skipped.
    """
    is_phi = arch.startswith("phi")

    fixed = ({
        "token_embd.weight": "model.embed_tokens.weight",
        "output_norm.weight": "model.final_layernorm.weight",
        "output_norm.bias": "model.final_layernorm.bias",
        "output.weight": "lm_head.weight",
        "output.bias": "lm_head.bias",
    } if is_phi else {
        "token_embd.weight": "model.embed_tokens.weight",
        "output_norm.weight": "model.norm.weight",
        "output.weight": "lm_head.weight",
    })
    if name in fixed:
        return fixed[name]

    m = re.match(r"blk\.(\d+)\.(.+)$", name)
    if not m:
        return None
    i, rest = m.group(1), m.group(2)

    if is_phi:
        per_block = {
            "attn_norm.weight": "input_layernorm.weight",
            "attn_norm.bias": "input_layernorm.bias",
            "attn_q.weight": "self_attn.q_proj.weight",
            "attn_q.bias": "self_attn.q_proj.bias",
            "attn_k.weight": "self_attn.k_proj.weight",
            "attn_k.bias": "self_attn.k_proj.bias",
            "attn_v.weight": "self_attn.v_proj.weight",
            "attn_v.bias": "self_attn.v_proj.bias",
            "attn_output.weight": "self_attn.dense.weight",
            "attn_output.bias": "self_attn.dense.bias",
            "ffn_up.weight": "mlp.fc1.weight",
            "ffn_up.bias": "mlp.fc1.bias",
            "ffn_down.weight": "mlp.fc2.weight",
            "ffn_down.bias": "mlp.fc2.bias",
        }
    else:
        per_block = {
            "attn_norm.weight": "input_layernorm.weight",
            "ffn_norm.weight": "post_attention_layernorm.weight",
            "attn_q.weight": "self_attn.q_proj.weight",
            "attn_q.bias": "self_attn.q_proj.bias",
            "attn_k.weight": "self_attn.k_proj.weight",
            "attn_k.bias": "self_attn.k_proj.bias",
            "attn_v.weight": "self_attn.v_proj.weight",
            "attn_v.bias": "self_attn.v_proj.bias",
            "attn_output.weight": "self_attn.o_proj.weight",
            "ffn_gate.weight": "mlp.gate_proj.weight",
            "ffn_up.weight": "mlp.up_proj.weight",
            "ffn_down.weight": "mlp.down_proj.weight",
        }
    suffix = per_block.get(rest)
    return f"model.layers.{i}.{suffix}" if suffix else None


def unpermute(w: np.ndarray, n_head: int, n_head_kv: int | None) -> np.ndarray:
    """Undo the Q/K permutation one model family applies during conversion.

    The converter reshapes attn_q and attn_k as:

        w.reshape(n_head, 2, d//n_head//2, *rest).swapaxes(1, 2).reshape(shape)

    to match llama.cpp's rotary-embedding implementation. Dequantizing back to HF **has to undo
    it**, or the query and key projections are wrong.

    **Only one family does this.** Another does not, so a round-trip check there passes
    completely -- and verifying on that one and assuming it generalises is wrong: it left 32
    tensors mismatched, with a largest relative difference of 1.68.
    """
    if n_head_kv is not None and n_head != n_head_kv:
        n_head = n_head_kv
    shape = w.shape
    return (w.reshape(n_head, shape[0] // n_head // 2, 2, *shape[1:])
             .swapaxes(1, 2)
             .reshape(shape))


def load_dequantized(gguf_path: str, hf_src: str | None = None,
                     override: dict[str, np.ndarray] | None = None
                     ) -> tuple[dict[str, torch.Tensor], dict[str, str], list[str], list[str]]:
    # `override` replaces a tensor's dequantized values by GGUF name, before the Q/K unpermute, so
    # weights computed outside llama.cpp (E62's per-row diagnostic) take the identical layout
    # path as a real file's. Overridden names are printed; a silent override would be a trap.
    r = GGUFReader(gguf_path)
    arch = ""
    for k, f in r.fields.items():
        if k == "general.architecture":
            arch = str(f.contents())
            break

    # one family needs the Q/K permutation undone; the head counts come from the HF config
    n_head = n_head_kv = None
    if arch == "llama" and hf_src:
        cfg_p = Path(hf_src) / "config.json"
        if cfg_p.exists():
            cfg = json.loads(cfg_p.read_text())
            n_head = cfg.get("num_attention_heads")
            n_head_kv = cfg.get("num_key_value_heads", n_head)

    out: dict[str, torch.Tensor] = {}
    types: dict[str, str] = {}
    skipped: list[str] = []
    generated: list[str] = []
    overridden: list[str] = []
    for t in r.tensors:
        name = str(t.name)
        if name in GENERATED_TENSORS:
            generated.append(name)
            continue
        hf = gguf_to_hf_name(name, arch)
        if hf is None:
            skipped.append(name)
            continue
        if override is not None and name in override:
            arr = np.asarray(override[name])
            overridden.append(name)
        elif t.tensor_type in (GGMLQuantizationType.F32, GGMLQuantizationType.F16):
            arr = np.array(t.data)
        else:
            arr = dequantize(t.data, t.tensor_type)
        arr = arr.astype(np.float32, copy=False)
        # undo the converter's Q/K reshaping for that family
        if n_head is not None and arr.ndim == 2:
            if hf.endswith("self_attn.q_proj.weight"):
                arr = unpermute(arr, n_head, n_head)
            elif hf.endswith("self_attn.k_proj.weight"):
                arr = unpermute(arr, n_head, n_head_kv)
        # GGUF stores dimensions in reverse order, so a 2D weight already reads as (out, in)
        out[hf] = torch.from_numpy(np.ascontiguousarray(arr))
        types[hf] = t.tensor_type.name
    for g in generated:  # printed rather than silent: an exemption has to be visible, or it
                         # becomes the next silent failure
        print(f"  [generated tensor, skipped] {g} (produced by the converter; no HF counterpart)")
    if skipped:
        print(f"  [note] unmapped tensors ({len(skipped)}): {skipped[:5]}")
    if override is not None:
        missing = sorted(set(override) - set(overridden))
        print(f"  [override] replaced the values of {len(overridden)} tensors"
              + (f"; {len(missing)} entries in the npz did not match: {missing[:5]}" if missing else ""))
        assert not missing, f"override npz has tensors absent from the GGUF: {missing[:5]}"
    return out, types, skipped, generated


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--hf-src", required=True, help="the original HF directory, for config and tokenizer")
    ap.add_argument("--out", help="output HF checkpoint directory; omit to verify without writing")
    ap.add_argument("--verify-against", action="store_true",
                    help="compare tensor by tensor against --hf-src; a BF16 GGUF should match exactly")
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16"])
    ap.add_argument("--override-npz", default=None,
                    help="npz of dequantized values keyed by GGUF tensor name; replaces those "
                         "tensors (E62's per-row diagnostic, which no GGUF can express)")
    a = ap.parse_args()

    verify_failed = False
    print(f"reading and dequantizing {Path(a.gguf).name} ...")
    ov = dict(np.load(a.override_npz)) if a.override_npz else None
    tensors, types, skipped, generated = load_dequantized(a.gguf, a.hf_src, ov)
    hist: dict[str, int] = {}
    for v in types.values():
        hist[v] = hist.get(v, 0) + 1
    print(f"  {len(tensors)} tensors ({len(generated)} generated tensors exempt); types {hist}")

    if a.verify_against:
        # Coverage has to reconcile first. The original check iterated only the **mapped**
        # tensors; unmapped ones landed in `skipped` and never counted towards the mismatch
        # total. So if an architecture's naming did not line up -- a different MLP naming, or a
        # converter fusing query, key and value into one tensor -- the gate would "pass" on a
        # handful of tensors and report that the mapping was correct, having verified almost
        # nothing.
        # This is the same class of silent failure, which produces plausible numbers, so it is
        # blocked here rather than downstream.
        if skipped:
            print(f"  ✗ **{len(skipped)} GGUF tensors did not map to an HF name** -- "
                  f"the check cannot cover them, so it must not be read as a pass")
            print(f"    unmapped: {skipped[:12]}{' ...' if len(skipped) > 12 else ''}")
            print("  -> this architecture needs an entry in gguf_to_hf_name, or it is out of scope here")
            return 1
        from transformers import AutoModelForCausalLM
        print("  loading the original HF weights to compare ...")
        ref = AutoModelForCausalLM.from_pretrained(a.hf_src, dtype=torch.float32)
        ref_sd = ref.state_dict()
        tied = ref.config.tie_word_embeddings
        n_exact = n_close = n_bad = 0
        worst = (0.0, "")
        for k, v in tensors.items():
            if k not in ref_sd:
                print(f"    [warn] the HF checkpoint has no {k}")
                continue
            rv = ref_sd[k].float()
            if rv.shape != v.shape:
                print(f"    [SHAPE] {k}: gguf {tuple(v.shape)} vs hf {tuple(rv.shape)}")
                n_bad += 1
                continue
            if torch.equal(rv, v):
                n_exact += 1
            else:
                d = (rv - v).abs().max().item()
                scale = rv.abs().max().item() or 1.0
                rel = d / scale
                if rel > worst[0]:
                    worst = (rel, k)
                (n_close := n_close + 1) if rel < 1e-6 else (n_bad := n_bad + 1)
        print(f"  per tensor: identical {n_exact}   close(<1e-6) {n_close}   mismatched {n_bad}"
              f"  generated tensors exempt {len(generated)}")
        print(f"  largest relative difference {worst[0]:.3e} at {worst[1] or '-'}")
        print(f"  tie_word_embeddings={tied}")
        # The coverage accounting has to reconcile: every GGUF tensor must be either compared or
        # explicitly exempted.
        # Without this, the `continue` on a tensor missing from HF lets it vanish from both sides
        # unnoticed.
        n_total = len(tensors) + len(generated)
        n_acct = n_exact + n_close + n_bad + len(generated)
        if n_acct != n_total:
            print(f"  ✗ coverage does not balance: {n_acct} != {n_total} (a tensor was neither compared nor exempted)")
            return 1
        if n_bad == 0:
            print("  -> mapping and layout are correct")
        else:
            # A genuine mismatch, the case this tool exists for, sets the failure flag and
            # returns 1; it is never outranked by the milder case of a generated tensor missing
            # from the allow-list.
            # `--verify-against` and `--out` can be given together, so the writing branch below
            # checks the failure flag as well as the skipped count: **a failed verification never
            # writes a checkpoint**.
            print("  -> ✗ some tensors do not match; fix that before continuing")
            verify_failed = True

    if a.out:
        if verify_failed:
            print("  ✗ round-trip verification failed: some tensors do not match -> **refusing to write**")
            return 1
        if skipped:
            print(f"  ✗ {len(skipped)} tensors were not mapped; refusing to write an incomplete checkpoint")
            return 1
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        dt = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[a.dtype]
        sd = {k: v.to(dt).contiguous() for k, v in tensors.items()}
        cfg = json.loads((Path(a.hf_src) / "config.json").read_text())
        if cfg.get("tie_word_embeddings") and "lm_head.weight" not in sd:
            pass  # tied weights: the output head shares the embedding and is not stored
        save_file(sd, str(out / "model.safetensors"), metadata={"format": "pt"})
        (out / "config.json").write_text(json.dumps(cfg, indent=2))
        for f in ["tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
                  "special_tokens_map.json", "generation_config.json"]:
            src = Path(a.hf_src) / f
            if src.exists():
                shutil.copy(src, out / f)
        print(f"  wrote HF checkpoint -> {out}")
    return 1 if verify_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
