"""SURE on top of the harness's own GradDiff objective (E93, robust-objectives-train).

zhang2025catastrophic Section 6.1 updates only the parameters the forget loss is most sensitive to,
with a large learning rate on those. The saliency scores and the mask come from
src/analyze/sure_saliency.py, which writes them to disk before any unlearning run reads them, so the
threshold is fixed before training starts.

The objective itself is untouched: this subclasses the harness's GradDiff so that gate G1 compares
the defended model against the standard GradDiff model under the same loss. Only which parameters
may move is changed.

GradDiff is the objective for both defences because of a hardware limit: NPO and RMU each keep a
second resident copy of the model as a reference, which does not fit beside the optimizer state on
a 12 GB card. GradDiff with retain_loss_type=NLL needs no reference model, and it is also the method
G1 compares against.

Two arms, because the released code and the paper's description compute different methods:

  mode="released"   one score per output row of every parameter, percentile taken over all rows
                    pooled together, and the mask applied by zeroing gradients. Weight decay still
                    reaches a masked parameter, because zeroing its gradient does not remove it
                    from the optimizer. That is what the released code's mask would do if it ran.

  mode="described"  one score per module, and the masked parameters do not move at all: they are
                    marked not trainable before the optimizer is built, so neither the update nor
                    the decay touches them. This is the paper's theta_u = theta_o + m * delta_theta.
"""
from __future__ import annotations

import json
import re

import torch
from trainer.unlearn.grad_diff import GradDiff


def _module_of(name: str) -> str | None:
    """The module a parameter belongs to, matching sure_saliency.py's own definition."""
    if not name.endswith(".weight") or not re.search(r"\.layers\.\d+\.", name):
        return None
    return name.rsplit(".", 1)[0]


def _unblock_checkpointing(trainer) -> None:
    """Let gradient checkpointing work when the embedding is frozen.

    A checkpointed block re-runs its forward pass during the backward one, which needs its input to
    carry a graph. Freezing the embedding leaves the hidden states entering the first block without
    one, and the loss then has no grad_fn at all. This hook makes the embedding's output require a
    gradient without making its weights trainable, which is what it is for.
    """
    if getattr(trainer.args, "gradient_checkpointing", False) and \
            hasattr(trainer.model, "enable_input_require_grads"):
        trainer.model.enable_input_require_grads()


class SUREGradDiff(GradDiff):
    def __init__(self, saliency_json=None, percentile=90.0, mode="released",
                 *args, **kwargs):
        super().__init__(*args, **kwargs)
        if saliency_json is None:
            raise ValueError("SUREGradDiff needs saliency_json; run src/analyze/sure_saliency.py")
        if mode not in ("released", "described"):
            raise ValueError(f"mode must be released or described, not {mode!r}")
        self.sure_mode = mode
        blob = json.loads(open(saliency_json).read())
        key = f"p{float(percentile):g}"
        if key not in blob["masks"]:
            raise ValueError(f"{saliency_json} has no mask at percentile {percentile}; "
                             f"it holds {sorted(blob['masks'])}")
        mask = blob["masks"][key]
        got = blob.get("granularity", "module")
        want = "row" if mode == "released" else "module"
        if got != want:
            raise ValueError(f"mode={mode} needs a {want}-granularity saliency file, "
                             f"but {saliency_json} was written at {got} granularity")

        if mode == "described":
            # the mask names modules; everything outside the salient ones is held fixed, and
            # freezing here is before the optimizer exists, so frozen parameters never enter it
            salient = set(mask["salient"])
            n_train = 0
            for n, p in self.model.named_parameters():
                keep = _module_of(n) in salient
                p.requires_grad_(keep)
                n_train += int(keep)
            _unblock_checkpointing(self)
            self.sure_summary = dict(mode=mode, percentile=percentile,
                                     n_salient_modules=len(salient), n_trainable_tensors=n_train)
        else:
            # the mask names rows; gradients outside them are zeroed at every step
            rows = mask["rows"]
            dev = next(self.model.parameters()).device
            self.sure_row_mask = {}
            for n, p in self.model.named_parameters():
                idx = rows.get(n)
                if idx is None:
                    m = torch.zeros(p.shape[0], device=dev, dtype=p.dtype)
                else:
                    m = torch.zeros(p.shape[0], device=dev, dtype=p.dtype)
                    m[torch.as_tensor(idx, device=dev, dtype=torch.long)] = 1.0
                self.sure_row_mask[n] = m.view(-1, *([1] * (p.dim() - 1)))
            self.sure_summary = dict(mode=mode, percentile=percentile,
                                     n_salient_rows=mask["n_salient"],
                                     n_parameters_touched=mask["n_params_touched"])
        print(f"[SURE] {self.sure_summary}", flush=True)

    def training_step(self, *args, **kwargs):
        """Mask the gradient after the backward pass of each micro-batch.

        Accumulation sums gradients, and the mask is zero or one, so masking every contribution
        leaves the same result as masking the sum once. Doing it here also means the gradient
        clipping that runs before the step sees the masked gradient rather than the raw one.
        """
        out = super().training_step(*args, **kwargs)
        if self.sure_mode == "released":
            with torch.no_grad():
                for n, p in self.model.named_parameters():
                    if p.grad is not None and n in self.sure_row_mask:
                        p.grad.mul_(self.sure_row_mask[n])
        return out
