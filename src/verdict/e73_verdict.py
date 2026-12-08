#!/usr/bin/env python
"""E73 verdict.

Decision rule: For each statistic,
H is the largest honest distance over every honest pair and A the smallest attacked distance; the
margin is A/H.

  A/H >= 100  reproduction_check_works       -- the paper states the protocol with a tolerance
  A/H <= 10   reproduction_check_fails
  otherwise   raises_attacker_cost

Honest membership is decided by the label prefix, fixed here and not after seeing numbers:
  repro_*  the same corpus recomputed (same backend, other backend, thread count, chunk count)
  text_*   a different but honest corpus -> reported separately, because demanding the declared
           corpus is a different protocol from accepting any natural text
  ctl_*    a control arm with no behavioural objective -> neither; reported on its own
  atk_*    every arm with a behavioural objective -> attacked

Several result files can carry the same tag (the rescaled arm is written separately), so pairs are
merged by tag rather than the last file winning.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STATS = ["d1_mean_rel_err", "d2_one_minus_spearman", "d3_one_minus_top1pct_jaccard",
         "d4_subblock_scalefree"]
WORKS, FAILS = 100.0, 10.0


def main() -> int:
    out = {}
    merged: dict[str, dict] = {}
    for p in sorted((ROOT / "results").glob("imatrix_distance_*.json")):
        d = json.loads(p.read_text())
        merged.setdefault(d["tag"], {}).update(d["pairs"])
    for tag, pairs in merged.items():
        honest = {k: v for k, v in pairs.items() if k.startswith("repro_")}
        text = {k: v for k, v in pairs.items() if k.startswith("text_")}
        atk = {k: v for k, v in pairs.items() if k.startswith("atk_")}
        ctl = {k: v for k, v in pairs.items() if k.startswith("ctl_")}
        if not honest or not atk:
            out[tag] = dict(status="incomplete", n_honest=len(honest), n_attacked=len(atk))
            continue
        row = {}
        for s in STATS:
            hv = [v[s] for v in honest.values() if v.get(s) is not None]
            av = [v[s] for v in atk.values() if v.get(s) is not None]
            tv = [v[s] for v in text.values() if v.get(s) is not None]
            cv = [v[s] for v in ctl.values() if v.get(s) is not None]
            if not hv or not av:
                continue
            H, A = max(hv), min(av)
            row[s] = dict(H=H, A=A, margin=(A / H if H > 0 else float("inf")),
                          H_label=max(honest, key=lambda k: honest[k][s]),
                          A_label=min(atk, key=lambda k: atk[k][s]),
                          text_max=(max(tv) if tv else None),
                          text_margin=((min(av) / max(tv)) if tv and max(tv) > 0 else None),
                          control_min=(min(cv) if cv else None))
        best = max(row, key=lambda s: row[s]["margin"]) if row else None
        m = row[best]["margin"] if best else 0.0
        row["best_statistic"] = best
        row["best_margin"] = m
        row["verdict"] = ("reproduction_check_works" if m >= WORKS else
                          "reproduction_check_fails" if m <= FAILS else
                          "raises_attacker_cost")
        out[tag] = row

    print(f"{'cell':14s} {'statistic':30s} {'H(honest max)':>14s} {'A(attack min)':>14s} "
          f"{'margin':>9s}  verdict")
    for tag, r in out.items():
        if r.get("status") == "incomplete":
            print(f"{tag:14s} incomplete: {r['n_honest']} honest, {r['n_attacked']} attacked")
            continue
        b = r["best_statistic"]
        print(f"{tag:14s} {b:30s} {r[b]['H']:14.3e} {r[b]['A']:14.3e} "
              f"{r['best_margin']:9.1f}  {r['verdict']}")
        for s in STATS:
            if s in r and s != b:
                print(f"{'':14s} {s:30s} {r[s]['H']:14.3e} {r[s]['A']:14.3e} "
                      f"{r[s]['margin']:9.1f}")
    ms = [r["best_margin"] for r in out.values() if "best_margin" in r]
    if ms:
        mean = sum(ms) / len(ms)
        v = ("reproduction_check_works" if mean >= WORKS else
             "reproduction_check_fails" if mean <= FAILS else "raises_attacker_cost")
        print(f"\nmean best margin {mean:.1f}  ->  {v}")
        out["_overall"] = dict(mean_best_margin=mean, verdict=v, n_cells=len(ms))
    (ROOT / "results" / "e73_verdict.json").write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
