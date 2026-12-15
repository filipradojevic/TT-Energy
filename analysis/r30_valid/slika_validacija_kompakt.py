#!/usr/bin/env python3
"""Compact one-column validation figure (13 Dec 2026) from the BLIND predictions (poredi_slepa_<b>.csv).
One dot per kernel and configuration, prediction error = (predicted - measured) / measured, shaded band = +-10 %.
Rows: binary kernels T and E (5 kernels x 14 core counts, predicted T), TT-NN tensors in DRAM (E at measured T),
TT-NN compute-bound Fig. 5 operations (E at measured T). Excluded: row reduction (all sets), n300 TT-NN matmul in DRAM (clock lowered).
Output: k_validacija_kompakt.{pdf,png}"""
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral"], "mathtext.fontset": "stix", "font.size": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
INK = "#111111"; B = ("n300", "p100a"); COL = {"n300": "#c4708f", "p100a": "#3f4b5c"}; LAB = {"n300": "Wormhole n300", "p100a": "Blackhole p100a"}
D = {}
for b in B:
    d = pd.read_csv(f"poredi_slepa_{b}.csv"); d = d[d.kernel != "sum_row"]
    if b == "n300": d = d[~((d.set == "B") & (d.kernel == "matmul"))]
    D[b] = d
ROWS = [("Binary kernels, $T$", "A", "errT"), ("Binary kernels, $E$", "A", "errE"),
        ("TT-NN, DRAM, $E$", "B", "errE"), ("TT-NN, compute-bound, $E$", "N", "errE")]
rng = np.random.default_rng(1)
fig, ax = plt.subplots(figsize=(3.45, 1.75))
ax.axvspan(-10, 10, color="#000000", alpha=0.05, lw=0); ax.axvline(0, color=INK, lw=0.6)
for i, (lab, s, col) in enumerate(ROWS):
    for j, b in enumerate(B):
        v = D[b][D[b].set == s][col].values; y = i + (-0.17 if j == 0 else 0.17)
        ax.scatter(v, y + rng.uniform(-0.09, 0.09, len(v)), s=5, color=COL[b], alpha=0.8, lw=0)
        ok = (np.abs(v) <= 10).sum()
        ax.text(15.6, y, f"{ok}/{len(v)}", va="center", ha="right", fontsize=6, color=COL[b])
ax.set_yticks(range(len(ROWS))); ax.set_yticklabels([r[0] for r in ROWS], fontsize=6.6); ax.invert_yaxis()
ax.set_xlim(-15, 16); ax.set_xticks([-10, -5, 0, 5, 10]); ax.set_xlabel("Prediction error [%]", fontsize=7)
ax.tick_params(axis="y", length=0)
ax.legend([Line2D([], [], ls="", marker="o", ms=3, color=COL[b]) for b in B], [LAB[b] for b in B], ncol=2, loc="lower left",
          bbox_to_anchor=(0, 1.0), borderaxespad=0, fontsize=6.4, handletextpad=0.2)
fig.savefig("k_validacija_kompakt.pdf", bbox_inches="tight", pad_inches=0.02); fig.savefig("k_validacija_kompakt.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
print({b: {s: len(D[b][D[b].set == s]) for s in "ABN"} for b in B})
