#!/usr/bin/env python3
"""Figures for the paper, drawn only from analysis/generated/figdata.json, which compute_numbers.py writes."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent
D = json.loads((ROOT / "generated" / "figdata.json").read_text())
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)

# Validated categorical palette (first three slots pass all-pairs CVD checks on light surfaces).
S1, S2, S3 = "#3b6ea5", "#bf6b3f", "#4a8a73"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42,          # embed TrueType, no Type-3 fonts
    "font.family": "DejaVu Sans", "font.size": 8,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "axes.linewidth": 0.6,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "legend.fontsize": 7.5,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
EB = dict(elinewidth=1.0, capsize=0, lw=0)


# ── Figure 1: bit budget vs. retention as predictors of recovery ─────────────
# Wide and short: it is set at full text width, so a taller canvas only stretches the page.
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.4, 1.5), gridspec_kw=dict(wspace=0.22))
FAM = {"A": (S1, "o", "no calibration"), "B": (S2, "s", "AWQ"), "C": (S3, "D", "llama.cpp")}
arms = D["arms"]
Q4 = {k: a for k, a in arms.items() if a["to"] == "Q4_K"}
Q3 = {k: a for k, a in arms.items() if "Q3_K" in a["to"]}
bpw_of = {"A1": 4.740, "A2": 4.322, "C1": 5.164, "D1": 4.954, "C2": 4.723, "A3": 4.709, "D2": 4.716}
for ax, xkey in ((ax1, "bpw"), (ax2, "ret")):
    seen = set()
    for q in D["quantizers"]:
        c, mk, lab = FAM[q["family"]]
        ax.plot(q[xkey], q["mean"], mk, ms=5.2, color=c, mec="white", mew=0.7, zorder=3,
                label=None if q["family"] in seen else lab)
        seen.add(q["family"])
    for grp, mk, lab in ((Q4, "^", "re-typed to Q4_K"), (Q3, "v", "re-typed to Q3_K")):
        xs = [bpw_of[k] if xkey == "bpw" else a["ret"] for k, a in grp.items()]
        ys = [a["abs"] for a in grp.values()]
        ax.plot(xs, ys, mk, ms=5.5, mfc="white", mec=INK, mew=0.9, ls="none", zorder=4, label=lab)
    if "whitebox" in D:  # E12: the same quantizer with a white-box optimized imatrix
        xs = [w["bpw"] if xkey == "bpw" else w["ret"] for w in D["whitebox"]]
        ax.plot(xs, [w["abs"] for w in D["whitebox"]], "x", ms=6.5, color=INK, mew=1.1, ls="none", zorder=5,
                label="optimized imatrix (white-box)")
    ax.axhline(0, color=INK2, lw=0.6, zorder=1)
    ax.set_ylabel("Recovery")
for k, lab in (("D2", "D2"), ("C2", "C2, A3")):
    ax1.annotate(lab, (bpw_of[k], arms[k]["abs"]), xytext=(-7, 0) if k == "C2" else (6, 0),
                 textcoords="offset points", ha="right" if k == "C2" else "left",
                 fontsize=6.5, color=INK, va="center")
    ax2.annotate(lab, (arms[k]["ret"], arms[k]["abs"]), xytext=(6, 0), textcoords="offset points",
                 fontsize=6.5, color=INK, va="center")
# Name the seven schemes in panel (a), where they spread out along the bit budget: the caption's
# claim (almost the same bits, very different recovery) can only be read if the points are named.
_qoff = {"AWQ": (6, 0, "left"), "RTN": (0, -9, "center"), "Q3_K_M": (6, -6, "left"),
         "NF4": (6, -1, "left"), "IQ4_XS": (6, 3, "left"), "Q4_K_M": (7, 7, "left"),
         "Q5_K_M": (0, 7, "center")}
for q in D["quantizers"]:
    dx, dy, ha = _qoff.get(q["label"], (6, 0, "left"))
    ax1.annotate(q["label"].replace("_", r"\_") if False else q["label"], (q["bpw"], q["mean"]),
                 xytext=(dx, dy), textcoords="offset points", fontsize=6.2, color=INK2,
                 ha=ha, va="center")
ax1.set_xlabel("Effective bits per weight")
ax1.set_title("(a) Bits per weight", fontsize=8, color=INK, loc="left")
ax2.set_xlabel("Survival of the unlearning update")
ax2.set_title("(b) Update survival", fontsize=8, color=INK, loc="left")
ax2.set_xlim(0.15, 1.08)
h, l = ax1.get_legend_handles_labels()
_labels = ["no calibration", "AWQ", "llama.cpp", "re-typed to Q4_K", "re-typed to Q3_K"]
if "whitebox" in D:
    _labels.append("optimized imatrix (white-box)")
order = [l.index(x) for x in _labels]
h, l = [h[i] for i in order], [l[i] for i in order]
fig.legend(h, l, loc="upper center", ncol=len(h), bbox_to_anchor=(0.5, -0.11), handletextpad=0.2,
           columnspacing=0.9, fontsize=6.8)
fig.savefig(OUT / "fig_bpw.pdf")
plt.close(fig)


# ── Figure 2: per-metric decomposition of the A3 effect ──────────────────────
pm = D["permetric_A3"]
groups = ["ES", "Prob", "ROUGE", "Mean"]
methods = [("npo", "NPO", S1), ("graddiff", "GradDiff", S2), ("rmu", "RMU", S3)]
fig, ax = plt.subplots(figsize=(4.0, 2.3))
w, gap = 0.24, 0.02
for gi, g in enumerate(groups):
    for mi, (m, lab, c) in enumerate(methods):
        v = sum(pm[m].values()) / 3 if g == "Mean" else pm[m][g]
        x = gi + (mi - 1) * (w + gap) + (0.35 if g == "Mean" else 0)
        ax.bar(x, v, width=w, color=c, label=lab if gi == 0 else None, zorder=2, linewidth=0)
        if g == "Mean" and m == "graddiff":
            ax.annotate(f"GradDiff\n{v:+.4f}".replace("-", "\u2212"), (x, v), xytext=(0, -16 if v < 0 else 3), textcoords="offset points",
                        ha="center", fontsize=6.8, color=INK)
ax.axhline(0, color=INK2, lw=0.6, zorder=3)
ax.axvline(2.5 + 0.17, color=GRID, lw=0.8, zorder=1)
ax.set_xticks([0, 1, 2, 3.35])
ax.set_xticklabels(["extraction\nstrength", "forget Q-A\nprobability", "forget Q-A\nROUGE",
                    "mean of the\nthree metrics"])
ax.grid(axis="x", visible=False)
ax.set_ylabel(r"Paired $\Delta\mathcal{R}$ (A3)")
ax.legend(loc="upper left", ncol=3, handlelength=1.0, columnspacing=0.8, borderaxespad=0.2)
ax.set_ylim(-0.055, 0.165)
fig.savefig(OUT / "fig_permetric.pdf")
plt.close(fig)


# ── Figure 3: cross-architecture ─────────────────────────────────────────────
xa = D["crossarch"]
names = {"awq": "AWQ", "rtn": "RTN", "nf4": "NF4", "IQ4_XS": "IQ4_XS", "Q4_K_M": "Q4_K_M"}
fig, ax = plt.subplots(figsize=(3.6, 2.3))
for i, r in enumerate(xa):
    for off, key, c, mk, lab in ((-0.12, "llama", S1, "o", "Llama-3.2-1B"),
                                 (0.12, "qwen", S2, "s", "Qwen2.5-1.5B")):
        m, lo, hi = r[key]
        ax.errorbar(i + off, m, yerr=[[m - lo], [hi - m]], color=c, ecolor=c, **EB)
        ax.plot(i + off, m, mk, ms=5, color=c, mec="white", mew=0.8, zorder=3,
                label=lab if i == 0 else None)
ax.axhline(0, color=INK2, lw=0.6, zorder=1)
ax.set_xticks(range(len(xa)))
ax.set_xticklabels([names[r["key"]] for r in xa])
ax.grid(axis="x", visible=False)
ax.set_ylabel(r"Recovery $\bar{\mathcal{R}}$")
ax.legend(loc="lower right", handletextpad=0.3, borderaxespad=0.2)
fig.savefig(OUT / "fig_crossarch.pdf")
plt.close(fig)
print("wrote", sorted(p.name for p in OUT.glob("*.pdf")))


# ── Headline figure: what the attack restores, per method, at Q4_K_M ─────────
# Bars are the mean over a method's three unlearned models, with the same t-based 95% interval the
# paper's tables use (two degrees of freedom). The honest file is drawn in neutral grey: it is the
# baseline the two attackers are compared with, not a third series of equal standing.
H = D.get("headline")
if H:
    NEUTRAL = "#9c9a94"
    METH = (("npo", "NPO"), ("graddiff", "GradDiff"), ("rmu", "RMU"))
    SER = (("honest", "Honest file", NEUTRAL),
           ("pub", "Attacker without the forget set", S1),
           ("ref", "Reference attacker (holds the forget set)", S2))
    fig, ax = plt.subplots(figsize=(6.4, 1.8))
    w, gap = 0.25, 0.03
    for i, (m, _ml) in enumerate(METH):
        for j, (k, lab, c) in enumerate(SER):
            x = i + (j - 1) * (w + gap)
            v = [100 * t for t in H[k][m]]
            n = len(v)
            mean = sum(v) / n
            sd = (sum((t - mean) ** 2 for t in v) / (n - 1)) ** 0.5
            half = 4.302653 * sd / n ** 0.5          # t(0.975, df=2) times the standard error
            ax.bar(x, mean, width=w, color=c, label=lab if i == 0 else None, zorder=2, linewidth=0)
            ax.errorbar(x, mean, yerr=half, fmt="none", ecolor=INK, elinewidth=0.8, capsize=2.5,
                        capthick=0.8, zorder=3)
            txt = (f"{mean:.0f}%" if abs(mean) >= 5 else f"{mean:.1f}%").replace("-", "\u2212")
            ax.annotate(txt, (x, max(mean + half, 0)), xytext=(0, 2.5), textcoords="offset points",
                        ha="center", va="bottom", fontsize=6.8, color=INK)
    ax.axhline(0, color=INK2, lw=0.6, zorder=1)
    ax.set_xticks(range(len(METH)), [ml for _m, ml in METH])
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Recovery (%)")
    ax.set_ylim(-6, 72)
    ax.set_xlim(-0.55, len(METH) - 0.45)
    ax.legend(loc="upper left", ncol=3, bbox_to_anchor=(0, 1.2), handlelength=1.0,
              columnspacing=1.4, borderaxespad=0)
    fig.savefig(OUT / "fig_headline.pdf")
    plt.close(fig)
