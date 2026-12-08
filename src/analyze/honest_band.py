#!/usr/bin/env python3
"""Print one audit statistic's honest re-derivation ceiling, read from the arms themselves.

The recomputation check's tolerance (Section 6.2, Appendix I) is the largest distance any honest
recomputation reaches across every environment arm E73 recorded. That band is not a constant: the
CUDA arms raise three of the four ceilings by 1.18-1.36x, so a copy of a ceiling elsewhere in the
tree would silently become a different experiment than the one it claims to be. So a script that
has to search at the ceiling reads it from here instead of carrying a number.

The row selection is the same as analysis/compute_numbers.py's band block: honest reproduction, version
and machine arms, skipping repro_chunks38 (a deliberately different chunk count) and any arm missing
one of the four statistics. Both must stay in step; if one changes, change the other.

    python src/analyze/honest_band.py d2      -> 2.85891...e-06

Full precision on purpose. Rounding a cap up would let a search past the band it claims to respect.
"""
import glob
import json
import pathlib
import sys

KEY = {"d1": "d1_mean_rel_err", "d2": "d2_one_minus_spearman",
       "d3": "d3_one_minus_top1pct_jaccard", "d4": "d4_subblock_scalefree"}
ROOT = pathlib.Path(__file__).resolve().parents[2] / "results"


def rows():
    out = []
    for fp in sorted(glob.glob(str(ROOT / "imatrix_distance*.json"))):
        try:
            d = json.loads(pathlib.Path(fp).read_text())
        except Exception:
            continue
        for lab, r in (d.get("pairs") or {}).items():
            if lab == "repro_chunks38":
                continue
            if not all(r.get(v) is not None for v in KEY.values()):
                continue
            if not (lab.startswith("repro_") or lab.startswith("version") or lab == "machine"):
                continue
            out.append({k: r[v] for k, v in KEY.items()})
    return out


def main(argv):
    if len(argv) != 2 or argv[1] not in KEY:
        print(f"usage: {argv[0]} {{{'|'.join(KEY)}}}", file=sys.stderr)
        return 2
    rs = rows()
    if not rs:
        print("no honest arms found under results/imatrix_distance*.json", file=sys.stderr)
        return 1
    print(repr(max(r[argv[1]] for r in rs)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
