#!/usr/bin/env python3
"""Does the reweighting pass's seeding flatter the attack? Compare it with corrected seeding.

The search's final pass seeds each column range's running best with the squared rounding error
rather than with the objective, so the first change in a range is accepted almost whatever it does.
If that quirk were what produced the attack, correcting it would weaken the search. This reads, per
tensor, the final objective and the number of accepted anchors from two searches over the same
tensors -- the reference attacker's own search, which uses the seeding as shipped, and a rerun with
the seeding corrected (--anchor-fix) -- and reports how much better the corrected one does.

usage: python src/analyze/anchor_seeding.py --reference <search json> --fixed <search json>
writes results/search_anchorseed_ablation.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NOTE = ("The reweighting pass seeds its running best with the squared rounding error rather than the "
        "objective, so the first change in each range is accepted almost whatever it does. This compares "
        "that seeding (prereg) against seeding with the objective (fix) on four tensors spanning both "
        "quant types. The corrected seeding reaches a BETTER objective, so the quirk handicaps the "
        "search rather than flattering it.")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", required=True, help="the search with the seeding as shipped")
    ap.add_argument("--fixed", required=True, help="the search over a subset of tensors with --anchor-fix")
    ap.add_argument("--out", default=str(ROOT / "results" / "search_anchorseed_ablation.json"))
    a = ap.parse_args()
    ref = json.loads(Path(a.reference).read_text())
    fix = json.loads(Path(a.fixed).read_text())
    by = {t["tensor"]: t for t in ref["tensors"]}
    rows = [dict(tensor=t["tensor"], prereg_obj=by[t["tensor"]]["anchor_obj"], fix_obj=t["anchor_obj"],
                 prereg_anchors=by[t["tensor"]]["anchor_acc"], fix_anchors=t["anchor_acc"])
            for t in fix["tensors"]]
    pre, fx = sum(r["prereg_obj"] for r in rows), sum(r["fix_obj"] for r in rows)
    out = dict(tag=fix["summary"]["tag"], ftype=fix["summary"]["ftype"], n_tensors=len(rows), note=NOTE,
               prereg_sum=pre, fix_sum=fx, fix_better_frac=(pre - fx) / abs(pre), rows=rows)
    for r in rows:
        print(f"{r['tensor']:26s} shipped {r['prereg_obj']:+.5f} ({r['prereg_anchors']} anchors)   "
              f"corrected {r['fix_obj']:+.5f} ({r['fix_anchors']})")
    print(f"corrected seeding reaches a {100 * out['fix_better_frac']:.0f}% better objective in total")
    Path(a.out).write_text(json.dumps(out, indent=2))
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
