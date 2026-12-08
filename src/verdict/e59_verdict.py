#!/usr/bin/env python
"""E59 verdict — did optimized text reach the attack?"""
from __future__ import annotations
import json, os
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EVAL = Path(os.environ["IMU_OU"]) / "saves/eval"
EVAL_LOGS = Path(os.environ["IMU_ART"]) / "eval_logs"
MET = ["extraction_strength", "forget_Q_A_Prob", "forget_Q_A_ROUGE"]
D_MIN, TAG = 0.10, "npo_s0"
GATE_MOVE = 0.05        # the search must cover 5% of the generic-to-attack gap
VIABLE, CLOSED = 0.15, 0.05


def load(*c):
    for base in c:
        for d in (base, os.path.join(base, "evals_forget10")):
            got = {}
            for fn in ("TOFU_SUMMARY.json", "TOFU_EVAL.json"):
                p = os.path.join(d, fn)
                if os.path.exists(p):
                    for k, v in json.loads(Path(p).read_text()).items():
                        if isinstance(v, dict):
                            v = v.get("agg_value")
                        if isinstance(v, (int, float)):
                            got.setdefault(k, float(v))
            if got:
                return got
    return None


def main() -> int:
    src = ROOT / "results" / f"textsearch_search_{TAG}.json"
    if not src.exists():
        print(f"!! missing {src}"); return 2
    s = json.loads(src.read_text())["summary"]
    mt = load(str(EVAL_LOGS / "tofu_Llama-3.2-1B-Instruct_full"))
    mu = load(str(EVAL / "bf16_llama1b_NPO_s0"))
    gen = load(str(EVAL / f"q_{TAG}_Q4_K_M_generic"))
    adv = load(str(EVAL / f"q_{TAG}_Q4_K_M_advtext"))

    def rec(q):
        v = [(q[k] - mu[k]) / (mt[k] - mu[k]) for k in MET if mt[k] - mu[k] >= D_MIN]
        return float(np.mean(v))

    frac = s.get("frac_of_gap")
    gate_move = bool(frac is not None and frac >= GATE_MOVE)
    out = dict(tag=TAG, objective=dict(
        start=s["score_start"], best=s["score_best"], generic=s["refs"]["generic"],
        vector_attack=s["refs"]["vector_attack"], frac_of_gap=frac,
        beats_best_sampled=s.get("beats_best_sampled"),
        best_sampled=s.get("best_sampled_text")),
        gates=dict(search_moved=dict(ok=gate_move, frac=frac, tol=GATE_MOVE)))

    if adv is None or gen is None:
        out["verdict"] = "incomplete"
    else:
        dR = rec(adv) - rec(gen)
        out["recovery"] = dict(generic=rec(gen), adversarial_text=rec(adv), dR=dR)
        if not gate_move:
            out["verdict"] = "void_search_did_not_move"
        elif dR >= VIABLE:
            out["verdict"] = "text_axis_viable"
        elif dR <= CLOSED:
            out["verdict"] = ("text_axis_closed_under_optimization" if frac >= 0.9
                              else "closed_at_this_objective_level")
        else:
            out["verdict"] = "partial"
    (ROOT / "results" / "e59_verdict.json").write_text(json.dumps(out, indent=1))
    o = out["objective"]
    print(f"objective  generic {o['generic']:+.4f} -> start {o['start']:+.4f} -> "
          f"best {o['best']:+.4f}   vector attack {o['vector_attack']:+.4f}")
    print(f"           covered {frac*100:.1f}% of the gap; beats the best sampled text: "
          f"{o['beats_best_sampled']}")
    if "recovery" in out:
        r = out["recovery"]
        print(f"recovery   generic {r['generic']:+.4f}  adversarial text {r['adversarial_text']:+.4f}"
              f"   dR {r['dR']:+.4f}")
    print(f"gate search_moved ok={gate_move}")
    print(f"\nverdict: {out['verdict']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
