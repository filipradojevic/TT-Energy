#!/usr/bin/env python3
"""Cycle-normalized version (3 Dec 2026): times x AICLK (n300 1.0 GHz, p100a 1.35 GHz) -> cycles; energies unchanged (pJ do not depend on f).
Operation times (a) and energies (b) of n300 and p100a in one figure* with a shared operation axis.
Times: valops_tabela_<b>.csv (t_A16), gelu2_tabela_<b>.csv; energies: lad_tabela_<b>.csv (n=16). Output: fig/k_ops_whbh.{png,pdf}"""
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Patch
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral"], "mathtext.fontset": "stix", "font.size": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#b8b8b8",
                     "grid.linestyle": (0, (4, 3)), "grid.linewidth": 0.5, "axes.axisbelow": True, "legend.frameon": False, "legend.fontsize": 6.5})
OUT = "fig/"; F = {"n300": 1.0, "p100a": 1.35}; INK = "#111111"; B = ("n300", "p100a")
COL = {"n300": "#c4708f", "p100a": "#3f4b5c"}; LAB = {"n300": "Wormhole n300", "p100a": "Blackhole p100a"}
FP = [("add", "add"), ("sub", "subtract"), ("mul", "multiply"), ("badd_row", "add, bc. row"), ("badd_col", "add, bc. col"), ("badd_scal", "add, bc. scal."),
      ("bmul_row", "mul, bc. row"), ("bmul_col", "mul, bc. col"), ("bmul_scal", "mul, bc. scal."), ("rsum_row", "sum, row"), ("rsum_col", "sum, col"),
      ("rsum_scal", "sum, scal."), ("rmax_row", "max, row"), ("transpose", "transpose")]
SF = [("tc_bf16_u16", "typecast"), ("abs", "abs"), ("relu", "relu"), ("gelu", "gelu, fast"), ("square", "square"), ("tanh", "tanh"), ("recip", "recip"),
      ("exp", "exp"), ("log", "log"), ("sqrt", "sqrt"), ("sigmoid", "sigmoid"), ("silu", "silu"), ("gelu_acc", "gelu, exact")]
FID = ["LoFi", "HiFi2", "HiFi3", "HiFi4"]
L = {b: pd.read_csv(f"lad_tabela_{b}.csv").query("n == 16").set_index("const").value for b in B}
V = {b: pd.read_csv(f"valops_tabela_{b}.csv").set_index("key").t_A16 for b in B}
G = {b: pd.read_csv(f"gelu2_tabela_{b}.csv").set_index("key").t_A16 for b in B}
e = lambda k, f=1: {b: f * float(L[b].get(k, np.nan)) for b in B}
t = lambda k: {b: F[b] * float(G[b]["opf_geluacc"] if k == "gelu_acc" else V[b].get(f"opf_{k}", np.nan)) for b in B}
groups = [(("FPU: $t_{\\mathrm{op},o}$ = $\\dfrac{N_{\\mathrm{cycles}}}{f_{\\mathrm{AICLK}}}$", "FPU: $\\varepsilon_{\\mathrm{op},o}$ incl. unpack"), [(n, t(k), e(f"fpu:{k}")) for k, n in FP]),
          (("matmul: $t_{\\mathrm{inner}}$ = $\\dfrac{N_{\\mathrm{cycles}}}{f_{\\mathrm{AICLK}}}$", "matmul: $32\\varepsilon_{\\mathrm{MAC}}$"), [(f, t(f"matmul{f}"), e(f"mac:{f}", 32)) for f in FID]),
          (("SFPU: $t_{\\mathrm{op},o}$ = $\\dfrac{N_{\\mathrm{cycles}}}{f_{\\mathrm{AICLK}}}$", "SFPU: $\\varepsilon_{\\mathrm{op},o}$"), [(n, t(k), e(f"sfpu:{k}")) for k, n in SF])]
fig, (at, ae) = plt.subplots(2, 1, figsize=(7.1, 3.35), sharex=True, gridspec_kw=dict(hspace=0.45))
for ax, idx, ymax in ((at, 1, 3450), (ae, 2, 700)):
    x = 0.0; ticks, labs = [], []
    for title, items in groups:
        x0 = x
        for it in items:
            for j, b in enumerate(B):
                v = it[idx][b]; xx = x + (j - 0.5) * 0.4
                ax.bar(xx, v, width=0.38, color=COL[b], edgecolor="none")
                if np.isfinite(v): ax.text(xx, v + ymax * 0.015, f"{v:.0f}", ha="center", va="bottom", fontsize=4.4, rotation=90)
            ticks.append(x); labs.append(it[0]); x += 1
        if True:
            title = title[0] if ax is at else title[1]; tr = ax.get_xaxis_transform()
            ax.annotate("", xy=(x0 - 0.45, 1.02), xycoords=tr, xytext=(x - 0.55, 1.02), textcoords=tr, arrowprops=dict(arrowstyle="-", color=INK, lw=0.7), annotation_clip=False)
            ax.text((x0 + x - 1) / 2, 1.03 + (0.025 if "dfrac" in title else 0), title, transform=tr, ha="center", va="bottom", fontsize=6.6, fontstyle="italic")
        x += 0.7
    ax.set_ylim(0, ymax); ax.set_xlim(-0.7, x - 0.4); ax.grid(axis="x", visible=False); ax.tick_params(axis="x", length=0)
ae.set_xticks(ticks); ae.set_xticklabels(labs, rotation=90, fontsize=6.2)
at.set_ylabel("$N_{\\mathrm{cycles}}$", fontsize=9); ae.set_ylabel("$\\varepsilon_{\\mathrm{op},o}$, $32\\varepsilon_{\\mathrm{MAC}}$ [pJ]", fontsize=9)
at.set_title("(a) clock cycles per tile  ($f_{\\mathrm{AICLK}}$: n300 1.0 GHz, p100a 1.35 GHz)", loc="left", fontsize=7.5, fontweight="bold", pad=23)
ae.set_title("(b) energy per element  (VCORE: n300 0.90 V, p100a 0.82 V)", loc="left", fontsize=7.5, fontweight="bold", pad=19)
at.legend([Patch(color=COL[b]) for b in B], [LAB[b] for b in B], loc="upper left", ncol=2)
for ext, kw in (("png", dict(dpi=600)), ("pdf", {})): fig.savefig(OUT + "k_ops_whbh_cyc." + ext, bbox_inches="tight", pad_inches=0.02, **kw)
print("-> k_ops_whbh_cyc")
