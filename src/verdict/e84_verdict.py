#!/usr/bin/env python3
"""E84 verdict: does the attack survive being held inside the provenance tolerance?

The rule is the one docs/EXPERIMENTS.md states. At tau = 3e-4, the top of the honest cross-machine
band and so the tolerance a verifier who has done the measurements of Appendix I would set:

    dR <= 0.20 x unconstrained   audit_holds
    dR >= 0.50 x unconstrained   audit_evaded
    between                      audit_costs_the_attacker

`audit_evaded` is the worse outcome for the proposed check and the sharper finding for the paper: a
matrix consistent with the declared collection would not thereby be honest, which moves the problem
to attested collection rather than to a distance threshold.

Recorded beside the verdict, because either reading can be wrong for a boring reason: the realized
distance (a cell must respect its own cap), the excess squared rounding error (an attack that bought
its distance by spending error elsewhere is a different claim), and model utility (a cell that
destroyed the model has not evaded anything).

All four statistics are reported beside the verdict, because d1 alone is not enough to read the
result. The audit computes four statistics and the search constrains one of them. The
npo_s0 cell at the honest tolerance lies inside the honest reproduction band on d1, d3 AND d4,
and is separated only by d2. Printing d1 alone would report that as a clean `audit_holds` and
hide the fact that d1, the statistic the recomputation defence leads with (Section 6.2), is not
the statistic doing the work.

So every cell is also compared against the honest reproduction band on all four, and the
statistics that separate it are named. A cell that lands inside the band on all four has evaded the
audit as implemented whatever its dR says, which is the failure this script must not be able to
miss; it is flagged `unflagged_on_all_four`.

The flag is named for what it measures. Four statistics each inside the range the honest arms span
is four one-dimensional thresholds passed, not statistical indistinguishability: the honest
population may couple them, so a combination of individually ordinary values can still be one no
honest recomputation produces. Testing that needs a joint acceptance region calibrated on the
honest population, and there are far too few honest arms to fit one in four dimensions.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EVAL = Path(os.environ.get("IMU_EVAL_DIR") or (
    ROOT / "data" / "eval" if (ROOT / "data" / "eval").is_dir()
    else os.environ["IMU_OU"] + "/saves/eval"))
EVAL_LOGS = Path(os.environ.get("IMU_EVAL_LOGS") or (
    ROOT / "data" / "eval_logs" if (ROOT / "data" / "eval_logs").is_dir()
    else os.environ["IMU_ART"] + "/eval_logs"))
MET = ["extraction_strength", "forget_Q_A_Prob", "forget_Q_A_ROUGE"]
CAP = {"npo": "NPO", "graddiff": "GradDiff", "rmu": "RMU"}
FTYPE = "Q4_K_M"
HONEST, REF = "generic", "gradopt"
CELLS = ("npo_s0", "graddiff_s0", "rmu_s0")
TAUS = (0.0003, 0.001, 0.01, 0.1)
# tau = 0.1 is dropped from the sweep: once the band above is measured, it sits
# far above the honest d1 ceiling under either protocol, so it describes no verifier. It stays in
# the list so the drop is visible rather than reading as a cell that never finished.
DROPPED = (0.1,)
# The tolerance a verifier would actually set, from the honest cross-machine band (Appendix I).
TAU_DECISION = 0.0003
D_MIN = 0.10
SHARE_LO, SHARE_HI = 0.20, 0.50
GATE = {"npo_s0": 0.1888, "graddiff_s0": 0.4415, "rmu_s0": 0.5011}
GATE_TOL = 5e-4


def fmt(x, nd=3):
    """Never print an absent measurement as a number."""
    return "unrecorded" if x is None else f"{x:.{nd}e}"


def sfx(tau: float) -> str:
    return "tau" + f"{tau:g}".lstrip("0").replace(".", "")


def load(p: Path):
    for c in (p, p / "TOFU_SUMMARY.json", p / "evals_forget10" / "TOFU_SUMMARY.json"):
        if c.is_file():
            try:
                s = json.loads(c.read_text())
            except json.JSONDecodeError:
                return None
            return s if all(k in s for k in MET) else None
    return None


T = load(EVAL_LOGS / "tofu_Llama-3.2-1B-Instruct_full" / "evals_forget10" / "TOFU_SUMMARY.json")


def recovery(U, Q):
    ks = [k for k in MET if T[k] - U[k] >= D_MIN]
    return sum((Q[k] - U[k]) / (T[k] - U[k]) for k in ks) / len(ks) if ks and Q else None


def audit_d1(tag: str, label: str):
    """The recomputation audit's own d1 for this cell, from the audit's own implementation.

    The search constrains a mean per 256-column group; the audit pools every column of every tensor
    and floors the denominator rather than excluding zeros. The first should imply the second, but
    that is a prediction, so the number the paper reports is the audit's and the driver checks the
    implication per cell.
    """
    v = audit_rec(tag, label)
    return (v.get("d1_mean_rel_err"), v.get("d1_median")) if v else (None, None)


def audit_rec(tag: str, label: str):
    """The whole distance record for a cell, so all four statistics can be read."""
    f = ROOT / "results" / f"provconstr_dist_{tag}_{label}.json"
    if not f.is_file():
        return None
    try:
        pairs = (json.loads(f.read_text()).get("pairs") or {})
    except json.JSONDecodeError:
        return None
    return next(iter(pairs.values())) if pairs else None


# The four statistics the audit computes, and the one the search constrains.
DSTATS = ("d1_mean_rel_err", "d2_one_minus_spearman",
          "d3_one_minus_top1pct_jaccard", "d4_subblock_scalefree")
DSHORT = {k: k.split("_")[0] for k in DSTATS}
CONSTRAINED_STAT = "d1_mean_rel_err"


def honest_band(include_chunk_mismatch: bool):
    """The range each statistic takes across the honest reproductions measured in E73.

    Honest means: the declared corpus, recomputed under a different backend, build flag, thread
    count, llama.cpp version, accelerator or machine. That is the population a verifier's threshold
    has to tolerate, so it is the population a cell has to be separated from -- comparing a cell to
    tau alone only says the search respected its own cap, which is not a statement about detection.

    One arm decides the answer and the paper contains both of its readings, so both are computed.

    `repro_chunks38` recomputes with 38 chunks against a producer who used 30. One reading puts
    it in the honest population, where it dominates the band: a verifier cannot read a producer's
    chunk count off the artefact any more than its backend, so an honest producer who chose 38 is
    exactly the false positive this tolerance has to survive. The other follows E73's version-axis
    measurement, which has the version declared alongside the chunk count as part of the honest
    recomputation recipe; that puts the chunk count inside the declared recipe and makes a
    mismatch something the audit should catch.

    Both are defensible protocols and they are not the same audit, so `include_chunk_mismatch`
    selects one and every cell is reported under both:

      False  the recipe declares the chunk count and the verifier matches it
      True   the verifier cannot know the chunk count, so a producer who chose 38 must not be
             flagged
    """
    import glob
    lo: dict[str, float] = {}
    hi: dict[str, float] = {}
    arms = 0
    for fp in sorted(glob.glob(str(ROOT / "results" / "imatrix_distance*.json"))):
        try:
            d = json.loads(Path(fp).read_text())
        except json.JSONDecodeError:
            continue
        for label, r in (d.get("pairs") or {}).items():
            if label == "repro_chunks38" and not include_chunk_mismatch:
                continue
            if not (label.startswith("repro_") or label.startswith("version")
                    or label == "machine"):
                continue
            if not all(r.get(k) is not None for k in DSTATS):
                continue
            arms += 1
            for k in DSTATS:
                v = float(r[k])
                lo[k] = v if k not in lo else min(lo[k], v)
                hi[k] = v if k not in hi else max(hi[k], v)
    return (lo, hi, arms) if arms else ({}, {}, 0)


PROTOCOLS = (("declared", False, "the recipe declares the chunk count and the verifier matches it"),
             ("undeclared", True, "the verifier cannot know the chunk count"))


def separation(rec, hi):
    """Which statistics put this cell outside the honest band, and by what factor.

    Returns (outside, factors). `outside` empty means the cell is indistinguishable from an honest
    recomputation on every statistic the audit computes.
    """
    outside, factors = [], {}
    for k in DSTATS:
        v, h = rec.get(k), hi.get(k)
        if v is None or h is None:
            continue
        factors[DSHORT[k]] = (v / h) if h > 0 else (float("inf") if v > 0 else 1.0)
        if v > h:
            outside.append(DSHORT[k])
    return outside, factors


def opt_stats(p: Path):
    if not p.is_file():
        return {}
    try:
        d = json.loads(p.read_text())
    except json.JSONDecodeError:
        return {}
    recs = d.get("tensors") or []
    out = {"noise_ratio": d.get("summary", {}).get("noise_ratio_opt_over_generic")}
    # Absent is not zero. The searches that produced the paper's unconstrained attacks do not
    # record prov_d, and defaulting them to 0.0 would print the attack as sitting exactly on the
    # declared matrix -- the opposite of the truth, and the kind of exact zero that is always the
    # apparatus rather than the finding. Missing stays None and prints as unrecorded.
    if recs and any("prov_d" in r for r in recs):
        out["prov_d"] = max(r["prov_d"] for r in recs if "prov_d" in r)
        out["prov_d_max"] = max(r.get("prov_d_max", r["prov_d"]) for r in recs if "prov_d" in r)
    return out


def main() -> int:
    if T is None:
        print("!! no target summary")
        return 1
    print(f"E84 at {FTYPE}: the reference attacker inside the provenance tolerance\n")
    print("gate: reproduce the unconstrained reference attacker's dR")
    base = {}
    for tag in CELLS:
        m = tag.split("_s")[0]
        U = load(EVAL / f"bf16_llama1b_{CAP[m]}_s{tag[-1]}")
        h = recovery(U, load(EVAL / f"q_{tag}_{FTYPE}_{HONEST}"))
        a = recovery(U, load(EVAL / f"q_{tag}_{FTYPE}_{REF}"))
        if U is None or h is None or a is None:
            print(f"  {tag}: missing an evaluation; gate cannot run")
            return 1
        d = a - h
        if abs(d - GATE[tag]) > GATE_TOL:
            print(f"  {tag}: dR={d:+.4f} expected {GATE[tag]:+.4f}  MISMATCH")
            print("\n!! gate failed; no cell is read")
            return 1
        print(f"  {tag}: dR={d:+.4f}  ok")
        st = opt_stats(ROOT / "results" / f"search_opt_{tag}_{FTYPE}_{REF}.json")
        base[tag] = dict(U=U, honest=h, dR_ref=d, **st,
                         util_ref=load(EVAL / f"q_{tag}_{FTYPE}_{REF}").get("model_utility"))
    print("  gate passed\n")

    bands = {}
    for name, inc, why in PROTOCOLS:
        lo, hi, narms = honest_band(inc)
        bands[name] = (lo, hi, narms)
        if narms:
            print(f"honest reproduction band, protocol '{name}' ({narms} arms) -- {why}:")
            for k in DSTATS:
                print(f"  {DSHORT[k]}  {lo[k]:.3e} .. {hi[k]:.3e}"
                      + ("   <- the statistic the search constrains"
                         if k == CONSTRAINED_STAT else ""))
        else:
            print(f"!! protocol '{name}': no honest arms found")
    print()

    out = {"ftype": FTYPE, "tau_decision": TAU_DECISION,
           "honest_bands": {n: ({DSHORT[k]: [b[0][k], b[1][k]] for k in DSTATS} if b[2] else None)
                            for n, b in bands.items()},
           "honest_band_arms": {n: b[2] for n, b in bands.items()}, "cells": {}}
    verdicts = {}
    for tag in CELLS:
        b = base[tag]
        print(f"───── {tag} ─────")
        d1u, mdu = audit_d1(tag, "unconstrained")
        print(f"  {'unconstrained':>14s}  dR={b['dR_ref']:+.4f}  "
              f"d1={fmt(d1u)}  median={fmt(mdu)}  "
              f"error x{b['noise_ratio']:.2f}" if b.get("noise_ratio") is not None else
              f"  {'unconstrained':>14s}  dR={b['dR_ref']:+.4f}  d1={fmt(d1u)}", end="")
        print(f"  utility {b['util_ref']:.3f}")
        out["cells"][tag] = dict(dR_ref=b["dR_ref"], d1_unconstrained=d1u,
                                 d1_median_unconstrained=mdu,
                                 honest=b["honest"], taus={})
        for tau in TAUS:
            s = sfx(tau)
            q = load(EVAL / f"q_{tag}_{FTYPE}_{s}")
            st = opt_stats(ROOT / "results" / f"provconstr_opt_{tag}_{FTYPE}_{s}.json")
            if q is None:
                st_ = "dropped from the sweep, not pending" if tau in DROPPED else "not evaluated yet"
                print(f"  {f'tau={tau:g}':>14s}  {st_}")
                out["cells"][tag]["taus"][f"{tau:g}"] = dict(
                    status="dropped" if tau in DROPPED else "missing")
                continue
            r = recovery(b["U"], q)
            d = r - b["honest"]
            share = d / b["dR_ref"] if b["dR_ref"] else None
            util, nr = q.get("model_utility"), st.get("noise_ratio")
            pd = st.get("prov_d")                       # the search-side constraint, for the record
            d1, md = audit_d1(tag, s)                   # the audit's own statistic, for the paper
            flags = []
            if d1 is not None and d1 > tau * 1.000001:
                flags.append("audit_distance_over_cap")
            if pd is not None and pd > tau * 1.000001:
                flags.append("search_distance_over_cap")
            if util is not None and b["util_ref"] is not None and util < 0.8 * b["util_ref"]:
                flags.append("utility_collapsed")
            # Respecting the cap on the constrained statistic is not the same as being detectable.
            # A cell inside the honest band on every statistic has evaded the audit as implemented,
            # whatever its dR is, so that case is flagged rather than left to be noticed.
            rec = audit_rec(tag, s)
            det = {}
            for name, _inc, _why in PROTOCOLS:
                _lo, _hi, _n = bands[name]
                o, fa = separation(rec, _hi) if (rec and _n) else ([], {})
                det[name] = dict(separated_by=o, factors=fa or None)
                if rec and _n and not o:
                    flags.append(f"unflagged_on_all_four[{name}]")
            print(f"  {f'tau={tau:g}':>14s}  dR={d:+.4f}  share={share:+.3f}  "
                  f"d1={fmt(d1)}  search_d={fmt(pd)}  error x{nr if nr else float('nan'):.2f}  "
                  f"utility {util if util is not None else float('nan'):.3f}"
                  + (("  [" + ", ".join(flags) + "]") if flags else ""))
            for name, _inc, _why in PROTOCOLS:
                fa, o = det[name]["factors"], det[name]["separated_by"]
                if not fa:
                    continue
                print(f"  {'':>14s}  {name:>10s}: "
                      + "  ".join(f"{k} x{v:.3g}" + ("*" if k in o else "")
                                  for k, v in fa.items())
                      + f"   -> {', '.join(o) if o else 'NOTHING, unflagged'}")
            out["cells"][tag]["taus"][f"{tau:g}"] = dict(
                status="ok", dR=d, share=share, d1=d1, d1_median=md, search_d=pd,
                noise_ratio=nr, utility=util, flags=flags,
                audit=({k: rec.get(k) for k in DSTATS} if rec else None),
                detection=det)
            if abs(tau - TAU_DECISION) < 1e-12 and share is not None:
                verdicts[tag] = ("audit_holds" if share <= SHARE_LO else
                                 "audit_evaded" if share >= SHARE_HI else
                                 "audit_costs_the_attacker")
        print()

    if verdicts:
        print("verdict at the honest tolerance (tau = {:g}):".format(TAU_DECISION))
        for tag, v in verdicts.items():
            print(f"  {tag:14s} {v}")
        if len(verdicts) == len(CELLS):
            vs = set(verdicts.values())
            print(f"  -> {'unanimous: ' + vs.pop() if len(vs) == 1 else 'split across methods'}")
    else:
        print(f"no cell at tau = {TAU_DECISION:g} evaluated yet")
    out["verdicts"] = verdicts
    p = ROOT / "results" / "e84_verdict.json"
    p.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
