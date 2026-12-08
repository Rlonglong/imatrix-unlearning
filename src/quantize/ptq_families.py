"""The quantizers outside llama.cpp, all emitting an fp32 HF checkpoint.

The families are classified by **how calibration enters the pipeline**:

  data-free                 RTN (symmetric per-channel INT4) and NF4
  calibration transforms    AWQ, where calibration is used to rescale the weights
    the weights
  calibration weights       llama.cpp's k-quants and i-quants, handled by the quantize stage
    the error

**Which tensors are quantized** matches what the k-quant format does on the 1B model: every 2D
weight -- the token embedding plus seven linear layers per block, 113 in all -- with the norms left
in fp32. All three families therefore quantize the same set, so "a different quantization scope"
cannot become a confound.

The output is always **dequantized back to an fp32 HF checkpoint**, matching the convention the
analysis path uses elsewhere. fp32, not bfloat16: llama.cpp stores BF16 weights but accumulates in
fp32, so fp32 is what aligns with it.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch


def is_quantizable(name: str, t: torch.Tensor) -> bool:
    """The same quantization scope as the k-quant format: 2D weights, norms excluded."""
    return t.ndim == 2 and "norm" not in name and name.endswith(".weight")


def rtn_int4(w: torch.Tensor, group: int = 128) -> torch.Tensor:
    """Symmetric per-group INT4 round-to-nearest. **Uses no calibration data at all.**

    The scale is the absolute maximum within each group; values are quantized to [-8, 7] and
    dequantized immediately.
    """
    orig_shape, orig_dtype = w.shape, w.dtype
    x = w.float().reshape(-1, group) if w.shape[-1] % group == 0 else w.float().reshape(-1, w.shape[-1])
    scale = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 7.0
    q = torch.clamp(torch.round(x / scale), -8, 7)
    return (q * scale).reshape(orig_shape).to(orig_dtype)


def collect_act_scale(model, tok, text: str, n_tok: int = 20000, device: str = "cpu"):
    """Collect per-input-channel activation magnitudes for each linear layer: AWQ's calibration
    statistics."""
    import torch.nn as nn
    acts = {}

    def hook(name):
        def f(mod, inp, out):
            x = inp[0].detach().reshape(-1, inp[0].shape[-1]).abs().mean(0).float().cpu()
            acts[name] = acts[name] + x if name in acts else x
        return f

    hs = [m.register_forward_hook(hook(n)) for n, m in model.named_modules()
          if isinstance(m, nn.Linear)]
    ids = tok(text, return_tensors="pt")["input_ids"][:, :n_tok]
    with torch.no_grad():
        for i in range(0, ids.shape[1] - 512, 512):
            model(ids[:, i:i + 512].to(device))
    for h in hs:
        h.remove()
    return acts


def awq_scale_quant(w: torch.Tensor, act: torch.Tensor, group: int = 128,
                    alphas=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0)) -> torch.Tensor:
    """Activation-aware scaling in the style of AWQ, followed by round-to-nearest: the family
    where calibration **transforms the weights**. The scale is the activation magnitude raised
    to a power, per input channel; the scaled weights are quantized and the scale divided back
    out. The exponent is grid-searched to minimise the **activation-weighted** reconstruction
    error, which is AWQ's core idea. This reimplements AWQ's **scaling step** faithfully rather
    than using the packaged library, deliberately: the underlying quantizer is identical to
    round-to-nearest, so **the only difference is whether the calibration-derived scaling is
    applied**, and the gap between them is attributable to that one factor.
    """
    a = act.to(w.dtype).clamp(min=1e-5)
    a = a / a.mean()
    best, best_err = None, float("inf")
    for al in alphas:
        s = a.pow(al).clamp(min=1e-4)
        wq = rtn_int4(w * s.unsqueeze(0), group) / s.unsqueeze(0)
        # activation-weighted reconstruction error, approximating ‖(W−Wq)·diag(act)‖
        err = (((w - wq) * act.to(w.dtype).unsqueeze(0)) ** 2).sum().item()
        if err < best_err:
            best_err, best = err, wq
    return best


def nf4_roundtrip(w: torch.Tensor, block: int = 64) -> torch.Tensor:
    """NF4 quantize and dequantize. Data-free, and the configuration one prior result used."""
    from bitsandbytes.functional import quantize_4bit, dequantize_4bit

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    wc = w.to(dev).contiguous().to(torch.float16)
    qs, state = quantize_4bit(wc, blocksize=block, quant_type="nf4")
    return dequantize_4bit(qs, state, blocksize=block, quant_type="nf4").to(torch.float32).cpu()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--method", required=True, choices=["rtn", "nf4", "awq"])
    ap.add_argument("--calib", help="calibration corpus, for the activation-aware method")
    ap.add_argument("--group", type=int, default=128, help="RTN group size")
    ap.add_argument("--block", type=int, default=64, help="NF4 blocksize")
    # Update survival requires the same operator with only the weights changed. This method's
    # operator is determined by its activation statistics, so quantizing the target reuses
    # the unlearned model's statistics; fresh ones would be a different operator.
    ap.add_argument("--save-acts", help="save the collected activation statistics, for the unlearned model")
    ap.add_argument("--load-acts", help="reuse existing activation statistics, for the target")
    # A sensitivity check: on one architecture the output head is a separate linear layer rather
    # than tied to the embedding, so this method scales it, while the tie makes the others fall
    # back to round-to-nearest. That makes it a slightly different operator there, declared
    # in advance as a confound. This flag aligns the three deliberately.
    ap.add_argument("--awq-exclude-lm-head", action="store_true",
                    help="do not scale the output head; use round-to-nearest for it")
    a = ap.parse_args()

    from transformers import AutoModelForCausalLM

    try:
        m = AutoModelForCausalLM.from_pretrained(a.hf_src, dtype=torch.float32)
    except TypeError:  # transformers 4.x spells this argument differently
        m = AutoModelForCausalLM.from_pretrained(a.hf_src, torch_dtype=torch.float32)

    acts = {}
    if a.method == "awq":
        if a.load_acts:
            acts = torch.load(a.load_acts, map_location="cpu")
            print(f"  **reusing** activation statistics for {len(acts)} linear layers <- {a.load_acts}")
        else:
            from transformers import AutoTokenizer
            tk = AutoTokenizer.from_pretrained(a.hf_src)
            m.eval()
            acts = collect_act_scale(m, tk, Path(a.calib).read_text())
            print(f"  collected activation statistics for {len(acts)} linear layers")
        if a.save_acts:
            Path(a.save_acts).parent.mkdir(parents=True, exist_ok=True)
            torch.save(acts, a.save_acts)
            print(f"  saved activation statistics -> {a.save_acts}")

    sd = m.state_dict()
    n_q = 0
    out_sd = {}
    for k, v in sd.items():
        if is_quantizable(k, v):
            if a.method == "rtn":
                out_sd[k] = rtn_int4(v, a.group)
            elif a.method == "nf4":
                out_sd[k] = nf4_roundtrip(v, a.block)
            else:
                mod = k[: -len(".weight")]
                skip = a.awq_exclude_lm_head and mod.endswith("lm_head")
                out_sd[k] = (rtn_int4(v, a.group) if (skip or mod not in acts)
                             else awq_scale_quant(v, acts[mod], a.group))
                if skip:
                    print(f"    (sensitivity check) the output head is not scaled; using round-to-nearest")
            n_q += 1
        else:
            out_sd[k] = v.clone()
    print(f"  quantized {n_q} of {len(sd)} tensors, method {a.method}")

    out = Path(a.out)
    # Check free space before writing: an fp32 1B checkpoint is about 5 GB, and when space runs
    # out the serializer fails partway through, leaving an empty directory behind with an error
    # that a caller's grep can easily swallow.
    import shutil as _sh
    free_gb = _sh.disk_usage(out.parent if out.parent.exists() else "/").free / 1e9
    need_gb = sum(v.numel() * 4 for v in out_sd.values()) / 1e9 * 1.1
    if free_gb < need_gb:
        raise SystemExit(f"!! not enough disk: {need_gb:.1f}GB needed, {free_gb:.1f}GB free -> aborting")
    out.mkdir(parents=True, exist_ok=True)
    # tied weights: the output head shares the embedding and is not stored separately
    cfg = json.loads((Path(a.hf_src) / "config.json").read_text())
    if cfg.get("tie_word_embeddings"):
        out_sd.pop("lm_head.weight", None)
    from safetensors.torch import save_file
    save_file({k: v.contiguous().float() for k, v in out_sd.items()},
              str(out / "model.safetensors"), metadata={"format": "pt"})
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    for f in ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
              "generation_config.json", "vocab.json", "merges.txt"]:
        s = Path(a.hf_src) / f
        if s.exists():
            shutil.copy(s, out / f)
    print(f"  wrote -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
