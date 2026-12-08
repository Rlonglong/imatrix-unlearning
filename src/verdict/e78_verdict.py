#!/usr/bin/env python3
"""E78 verdict: is there a usable setting for the error screen of Section 6.1?

The rule is the one docs/EXPERIMENTS.md states.

Section 6.1 screens a file by how much its squared rounding error exceeds an honest file's. For
the screen to have a usable setting, the attacker's excess must sit above the spread between two
honest files. The attacker's side is measured: 0.87-0.90% at the tightest cap tested. One
alternative text puts the honest side at 0.5%, a margin of only 1.7-1.8, which is why the honest
side rather than the attack is the weakest link; H below takes it over every natural text.

Let H be the largest excess any natural text shows over the generic corpus, and A the smallest
excess the tightest-capped attacker shows (eps = 0.01):

    A / H >= 2.0    screen_has_a_usable_setting
    A / H <= 1.0    screen_has_no_usable_setting
    between         margin_too_thin_to_rely_on

A ratio below 1 means an honest text choice moves the error further than the attacker does, so no
threshold separates them at all. The decision rule is deliberately harsher than "a threshold
exists": a factor under two on a quantity whose honest side is this sensitive to a corpus choice
is not something a verifier can be asked to set.
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RATIO_HI, RATIO_LO = 2.0, 1.0
# The attacker's own excess at the tightest cap, read from the sweep rather than typed.
EPS_ARMS = ("eps001",)


def attacker_excess():
    out = {}
    for f in sorted(glob.glob(str(ROOT / "results" / "search_opt_*_Q4_K_M_eps001.json"))):
        try:
            s = json.loads(Path(f).read_text()).get("summary") or {}
        except json.JSONDecodeError:
            continue
        nr = s.get("noise_ratio_opt_over_generic")
        if nr:
            out[Path(f).stem.replace("search_opt_", "").replace("_Q4_K_M_eps001", "")] = \
                100.0 * (nr - 1.0)
    return out


def main() -> int:
    rows = []
    for f in sorted(glob.glob(str(ROOT / "results" / "texterr_*.json"))):
        try:
            d = json.loads(Path(f).read_text())
        except json.JSONDecodeError:
            continue
        if d.get("excess_pct") is not None:
            rows.append(d)
    if not rows:
        print("E78: no text measured yet")
        return 0

    print("honest excess squared error, by calibration text, against the generic corpus\n")
    by_tag = {}
    for d in sorted(rows, key=lambda x: -abs(x["excess_pct"])):
        by_tag.setdefault(d["tag"], []).append(d)
        pt = d.get("per_tensor_ratio") or {}
        print(f"  {d['tag']:12s} {d['text']:22s} {d['excess_pct']:+8.3f}%"
              + (f"   per-tensor {pt['min']:.4f}..{pt['max']:.4f}" if pt else ""))

    H = max(abs(d["excess_pct"]) for d in rows)
    worst = max(rows, key=lambda d: abs(d["excess_pct"]))
    print(f"\nwidest honest text effect: {H:.3f}%  ({worst['tag']} / {worst['text']})")
    print(f"  measured over {len(rows)} text-model cells, "
          f"{len({d['text'] for d in rows})} distinct texts")

    att = attacker_excess()
    out = {"n_cells": len(rows), "n_texts": len({d["text"] for d in rows}),
           "honest_max_pct": H, "honest_worst": [worst["tag"], worst["text"]],
           "attacker_pct": att, "rows": rows}
    if att:
        A = min(att.values())
        out["ratio"] = A / H if H > 0 else None
        print(f"attacker at the tightest cap: {A:.3f}% (min over {len(att)} models)")
        print(f"  ratio attacker / honest = {A / H:.2f}")
        out["verdict"] = ("screen_has_a_usable_setting" if A / H >= RATIO_HI else
                          "screen_has_no_usable_setting" if A / H <= RATIO_LO else
                          "margin_too_thin_to_rely_on")
        print(f"\nverdict: {out['verdict']}")
    else:
        out["verdict"] = "incomplete_no_attacker_arm"
        print("\nverdict: incomplete -- the eps=0.01 arm is not on disk")
    p = ROOT / "results" / "e78_verdict.json"
    p.write_text(json.dumps(out, indent=2))
    print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
