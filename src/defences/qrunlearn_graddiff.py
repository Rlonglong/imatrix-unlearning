"""QRUnlearn on top of the harness's own GradDiff objective (E93, robust-objectives-train).

wang2026landscape adds two components to a standard unlearning objective. Both are prepared offline
by src/analyze/qrunlearn_scores.py, which writes the layer scores and the selected weights to disk
before any unlearning run reads them:

  forget-critical optimization   only the top-K decoder layers stay trainable
  sensitivity-guided noise       the selected weights are perturbed by a quantization step

The objective is untouched, so gate G1 compares the defended model against the standard
GradDiff model under the same loss. See sure_graddiff.py for why GradDiff is the objective for both
defences.

The two noise arms, because the released code and the paper's description perturb differently:

  noise_mode="released"   additive uniform noise of one INT4 step derived from each row's absmax,
                          over whole rows. No rounding, and a grid that matches neither this
                          project's quantizer nor the one that repository evaluates against.

  noise_mode="described"  the rounding the paper states, taken from llama.cpp's own Q4_K quantizer
                          rather than modelled, so the selected weights land on the grid the
                          downstream quantizer would actually put them on.

Timing is the released code's in both arms: the perturbation is applied once, to the initialization,
before the optimizer exists. `noise_every` re-applies it every N optimizer steps instead, which is
closer to the paper's description of noise shaping the basin during training; it costs a pass of the
quantizer over the selected matrices each time, so it is off by default and recorded when used.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from trainer.unlearn.grad_diff import GradDiff

# the components live in this project, not in the harness
_REPO = Path(__file__).resolve().parents[2]
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))
from analyze.qrunlearn_scores import honest_imatrices, noise_described, noise_released  # noqa: E402


class QRUnlearnGradDiff(GradDiff):
    def __init__(self, layerscores_json=None, outliers_npz=None, top_k=10,
                 noise_mode="released", noise_scale=1.0, imatrix=None, noise_every=0,
                 *args, **kwargs):
        super().__init__(*args, **kwargs)
        if noise_mode not in ("released", "described"):
            raise ValueError(f"noise_mode must be released or described, not {noise_mode!r}")
        self.qr_mode = noise_mode
        self.qr_scale = float(noise_scale)
        self.qr_every = int(noise_every)
        self.qr_sel = {k: v for k, v in np.load(outliers_npz).items()} if outliers_npz else {}
        self.qr_imats = honest_imatrices(imatrix) if noise_mode == "described" else {}

        # component 2, before the optimizer is built so frozen parameters never enter it
        n_train = None
        if layerscores_json:
            blob = json.loads(Path(layerscores_json).read_text())
            keep = set(blob["trainable_layers"][:top_k] if top_k else blob["trainable_layers"])
            n_train = 0
            for n, p in self.model.named_parameters():
                lid = n.split("layers.")[1].split(".")[0] if "layers." in n else ""
                trainable = lid.isdigit() and int(lid) in keep
                p.requires_grad_(trainable)
                n_train += int(trainable)
            self.qr_layers = sorted(keep)
            # a checkpointed block needs its input to carry a graph, and freezing the embedding
            # leaves the first block's input without one; see sure_graddiff._unblock_checkpointing
            if getattr(self.args, "gradient_checkpointing", False) and \
                    hasattr(self.model, "enable_input_require_grads"):
                self.model.enable_input_require_grads()
        else:
            self.qr_layers = None

        # component 1
        touched = self._apply_noise() if self.qr_sel else 0
        # Where the perturbation came from, stated rather than left to be inferred. The described
        # arm's rounding is applied beforehand by the robust-objectives-noise step of
        # experiments/09_unlearning_side.sh, on the machine with the verified llama.cpp build, so
        # this trainer perturbs nothing and must not be read as having trained without noise.
        self.qr_summary = dict(noise_mode=noise_mode,
                               noise_source=("trainer" if self.qr_sel else "checkpoint"),
                               noise_scale=self.qr_scale,
                               noise_every=self.qr_every, trainable_layers=self.qr_layers,
                               n_trainable_tensors=n_train, n_perturbed=touched,
                               imatrix_used=bool(self.qr_imats))
        print(f"[QRUnlearn] {self.qr_summary}", flush=True)

    @torch.no_grad()
    def _apply_noise(self) -> int:
        total = 0
        for n, p in self.model.named_parameters():
            sel = self.qr_sel.get(n)
            if sel is None:
                continue
            if self.qr_mode == "released":
                total += noise_released(p.data, sel[:, 0], self.qr_scale)
            else:
                total += noise_described(p.data, sel, self.qr_imats.get(n), self.qr_scale)
        return total

    def training_step(self, *args, **kwargs):
        out = super().training_step(*args, **kwargs)
        if self.qr_every and self.state.global_step and \
                self.state.global_step % self.qr_every == 0:
            self._apply_noise()
        return out
