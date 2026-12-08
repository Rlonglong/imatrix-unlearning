#!/usr/bin/env python3
"""Is the larger checkpoints' weak attack a scale effect, or a depth effect?

Section 5.5 and Appendix G.2 report that the reference attacker is far weaker on three
third-party Llama-3.2-3B checkpoints than on the 1B models, with scale and an unknown training
recipe changing together. Appendix G.4 shows, on 1B and within one method, that training longer
weakens the attack sharply: between its shallowest and deepest arm the effect falls from +0.44 to
+0.03 while the relative update grows from 0.0011 to 0.0028.

This script puts the two on the same axis, using only numbers both sections already produce: the
relative update size ||dW|| / ||W_MT|| from the fingerprint files, and dR from the verdicts. If the
3B checkpoints were unlearned deeper than the 1B models, and if their dR is what the 1B depth
relation reaches at that depth, then depth alone accounts for the size of the effect and the data
cannot attribute it to scale.

Nothing here is a new measurement, and nothing here decides the question: the depth relation is four
points of one method at one seed, and a relative update need not mean the same thing at two model
sizes. What it does is say whether scale is required as an explanation, or merely available as one.

Inputs, all under results/:
  - the 1B depth sweep (GradDiff, seed 0): fingerprints depth_fingerprint_e10_cuda.json (10 epochs)
    and depth_fingerprint_mac_graddiff_s0_e{20,30,45}.json, and dR per epoch count from
    e89_verdict.json;
  - the three 3B checkpoints: fingerprint.json, and dR_3b per method from e50_verdict.json;
  - the 1B NPO reference fingerprint, key NPO_cuda of scale_armb_control_fingerprint.json.

Output: results/scale_depth_confound.json
"""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"


def fp(name: str, method: str):
    """Relative update size and the share of tensors updated, from a fingerprint file."""
    p = RES / name
    if not p.is_file():
        return None
    m = json.loads(p.read_text()).get("methods", {}).get(method)
    return None if m is None else (m["rel_update"], m["frac_updated"])


def main() -> int:
    # the 1B depth sweep: one method, one seed, four training lengths
    depth_fp = {10: ("depth_fingerprint_e10_cuda.json", "GradDiff"),
                20: ("depth_fingerprint_mac_graddiff_s0_e20.json", "GradDiff"),
                30: ("depth_fingerprint_mac_graddiff_s0_e30.json", "GradDiff"),
                45: ("depth_fingerprint_mac_graddiff_s0_e45.json", "GradDiff")}
    v44 = json.loads((RES / "e89_verdict.json").read_text())
    d_by_ep = {a["epochs"]: a["dR"] for a in v44["arms"]}

    depth = []
    for ep, (f, meth) in sorted(depth_fp.items()):
        got = fp(f, meth)
        if got is None or ep not in d_by_ep:
            continue
        depth.append(dict(epochs=ep, rel_update=got[0], frac_updated=got[1], dR=d_by_ep[ep]))
    if len(depth) < 2:
        print("!! the depth sweep's fingerprints are not all on disk")
        return 1

    # the three third-party 3B checkpoints
    v41 = json.loads((RES / "e50_verdict.json").read_text())
    dR_3b = {c["method"]: c["dR_3b"] for c in v41["cells"]}
    big = []
    for meth in ("NPO", "GradDiff", "RMU"):
        got = fp("fingerprint.json", meth)
        if got is None or meth not in dR_3b:
            continue
        big.append(dict(method=meth, rel_update=got[0], frac_updated=got[1], dR=dR_3b[meth]))

    # the 1B reference points of the same methods, where a fingerprint exists
    base = {}
    for meth, f, key in (("NPO", "scale_armb_control_fingerprint.json", "NPO_cuda"),
                         ("GradDiff", "depth_fingerprint_e10_cuda.json", "GradDiff")):
        got = fp(f, key)
        if got:
            base[meth] = got[0]

    deepest = max(depth, key=lambda a: a["rel_update"])
    out = dict(
        note="relative update against dR, for the 1B depth sweep and the 3B checkpoints",
        depth_1b=depth, scale_3b=big, base_1b=base,
        deepest_1b=dict(epochs=deepest["epochs"], rel_update=deepest["rel_update"], dR=deepest["dR"]),
    )

    # how much deeper each 3B checkpoint is than (a) the deepest 1B arm, (b) its own 1B counterpart
    for b in big:
        b["vs_deepest_1b"] = b["rel_update"] / deepest["rel_update"]
        if b["method"] in base:
            b["vs_own_1b"] = b["rel_update"] / base[b["method"]]
        # the 3B effect against the deepest 1B arm's effect
        b["dR_over_deepest_1b"] = (b["dR"] / deepest["dR"]) if deepest["dR"] else None

    # The reading. Every 3B checkpoint deeper than the deepest 1B arm, with an effect no larger than
    # that arm's, means a 1B model taken to a comparable depth already loses what these lose.
    all_deeper = all(b["vs_deepest_1b"] > 1 for b in big)
    gd = next((b for b in big if b["method"] == "GradDiff"), None)
    same_method_on_curve = bool(gd and gd["vs_deepest_1b"] > 1 and gd["dR"] <= deepest["dR"])
    out["all_3b_deeper_than_deepest_1b"] = all_deeper
    out["same_method_consistent_with_depth"] = same_method_on_curve
    out["verdict"] = ("depth_suffices_to_explain" if all_deeper and same_method_on_curve
                      else "scale_still_required")
    out["caveats"] = [
        "the depth relation is four points, one method (GradDiff), one seed, at 1B",
        "a relative update need not correspond to the same behavioural depth at two model sizes",
        "RMU updates only %.0f%% of tensors, so its relative update is not comparable with the others"
        % (100 * next(b["frac_updated"] for b in big if b["method"] == "RMU")),
        "the third-party recipe is unknown, so recipe remains confounded with both depth and scale",
    ]
    (RES / "scale_depth_confound.json").write_text(json.dumps(out, indent=1) + "\n")

    print(f"{'1B depth sweep':<22}{'rel_update':>12}{'dR':>10}")
    for a in depth:
        print(f"  {a['epochs']:>3} epochs{'':<11}{a['rel_update']:>12.5f}{a['dR']:>+10.4f}")
    print(f"\n{'3B third-party':<22}{'rel_update':>12}{'dR':>10}{'x deepest 1B':>14}{'x own 1B':>10}")
    for b in big:
        print(f"  {b['method']:<20}{b['rel_update']:>12.5f}{b['dR']:>+10.4f}"
              f"{b['vs_deepest_1b']:>14.2f}{(b.get('vs_own_1b') or float('nan')):>10.2f}")
    print(f"\nevery 3B checkpoint deeper than the deepest 1B arm: {all_deeper}")
    print(f"same-method (GradDiff) point consistent with the depth relation: {same_method_on_curve}")
    print(f"verdict: {out['verdict']}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except FileNotFoundError as e:
        raise SystemExit(f"!! {e.filename} does not exist yet")
