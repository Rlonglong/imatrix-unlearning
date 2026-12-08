#!/usr/bin/env python3
"""Summarise the llama.cpp version axis of the honest recomputation.

The version axis recomputes the honest importance matrix with a newer llama.cpp release on the same
second machine, so the machine cancels and only the version differs. The distance it reports is
exactly zero, and a zero says nothing about why. This records why: the newer release writes a file
twice the size, with two record kinds the pinned one does not have, while every value the quantizer
reads out of it is bit for bit the same. It also records how far apart the two releases are -- the
commits between them and the lines changed in the collector -- so that "the version does not move
the matrix" is read against the size of the change rather than taken as a statement about a trivial
one.

Inputs: for each model, the matrix the pinned release collected on the second machine,
<tag>-remote.imatrix.gguf, and the one the newer release collected there,
<tag>-remote-<release>.imatrix.gguf, both under $IMU_ART/imatrix; and the llama.cpp clone at
$IMU_LLAMACPP, which has both commits.

usage: python src/analyze/version_axis_summary.py [--release b11989]
writes results/reproduce_version_axis.json
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from imat.ggml_quant import load_imatrix_as_quantize_sees  # noqa: E402

ART = Path(os.environ["IMU_ART"])
LC = Path(os.environ["IMU_LLAMACPP"])
PINNED = "936918514ce522b553c0fd80b169a6440e6096c6"
MODELS = {"npo_s0": "1b", "graddiff_s0": "1b", "rmu_s0": "1b",
          "llama3b_NPO_s0": "3b", "llama3b_GradDiff_s0": "3b", "llama3b_RMU_s0": "3b"}


def git(*a: str) -> str:
    return subprocess.run(["git", "-C", str(LC), *a], capture_output=True, text=True,
                          check=True).stdout.strip()


def records(path: Path) -> tuple[int, list[str]]:
    from gguf import GGUFReader
    names = [str(t.name) for t in GGUFReader(str(path)).tensors]
    return len(names), sorted({n.rsplit(".", 1)[1] for n in names})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", default="b11989")
    ap.add_argument("--out", default=str(ROOT / "results" / "reproduce_version_axis.json"))
    a = ap.parse_args()
    current = git("rev-list", "-n", "1", a.release)
    added_removed = git("diff", "--numstat", PINNED, current, "--", "tools/imatrix/imatrix.cpp").split()
    out = dict(pinned_commit=PINNED, pinned_date=git("log", "-1", "--format=%cs", PINNED),
               current_tag=a.release, current_commit=current,
               current_date=git("log", "-1", "--format=%cs", current),
               commits_between=int(git("rev-list", "--count", f"{PINNED}..{current}")),
               imatrix_tool_lines_changed=int(added_removed[0]) + int(added_removed[1]),
               models={})
    for tag, scale in MODELS.items():
        pa = ART / "imatrix" / f"{tag}-remote.imatrix.gguf"
        pb = ART / "imatrix" / f"{tag}-remote-{a.release}.imatrix.gguf"
        if not (pa.is_file() and pb.is_file()):
            print(f"!! {tag}: missing {pa.name if not pa.is_file() else pb.name}; skipped")
            continue
        va, vb = load_imatrix_as_quantize_sees(str(pa)), load_imatrix_as_quantize_sees(str(pb))
        common = sorted(set(va) & set(vb))
        diff = max(float(np.max(np.abs(va[k] - vb[k]))) for k in common)
        nbytes = sum(int(np.count_nonzero(va[k].view(np.uint8) != vb[k].view(np.uint8))) for k in common)
        (ra, ka), (rb, kb) = records(pa), records(pb)
        out["models"][tag] = dict(scale=scale, n_tensors_compared=len(common), max_abs_diff=diff,
                                  differing_bytes=nbytes, values=sum(va[k].size for k in common),
                                  records_pinned=ra, records_current=rb,
                                  record_kinds_pinned=ka, record_kinds_current=kb,
                                  bytes_pinned=pa.stat().st_size, bytes_current=pb.stat().st_size)
        m = out["models"][tag]
        print(f"{tag:22s} {m['n_tensors_compared']} tensors, max |diff| {diff:g}, "
              f"{nbytes} differing bytes, {m['bytes_current'] / m['bytes_pinned']:.2f}x the size")
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
