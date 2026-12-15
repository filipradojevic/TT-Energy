#!/usr/bin/env python3
"""Compact version of k_dm_whbh (figure*, 2 rows x 4 panels): (a-d) tau_r / tau_w on NoC0 / NoC1, (e) k_copy, (f) tau_c2c,
(g) tau_mc,data, (h) t_sig. n300 rose, p100a slate; B_p = shade. Output: fig/k_dm_whbh.{png,pdf}"""
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Patch
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral"], "mathtext.fontset": "stix", "font.size": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#b8b8b8",
                     "grid.linestyle": (0, (4, 3)), "grid.linewidth": 0.5, "axes.axisbelow": True, "legend.frameon": False, "legend.fontsize": 5.8})
OUT = "fig/"; INK = "#111111"; BOARDS = ("n300", "p100a")
C = {"n300": {1: "#e8a8c2", 8: "#9c4a6c"}, "p100a": {1: "#aab6c8", 8: "#3f4b5c"}}
NS = [1, 16, 36, 56]
D = {b: pd.read_csv(f"dmcal_tabela_{b}.csv") for b in BOARDS}
def ttl(a, s): a.set_title(s, loc="left", fontsize=7.5, fontweight="bold", color=INK, pad=2)
def tau(b, mode, cb, cn, noc, B, n):
    v = D[b][(D[b]["mode"] == mode) & (D[b][cb] == B) & (D[b][cn] == noc) & (D[b].n == n)].tau_ns
    return float(v.iloc[0]) if len(v) else np.nan
def kc(b, nr, nw):
    d = D[b]; pts = {}
    for _, q in d[(d["mode"] == "copy") & (d.nocr == nr) & (d.nocw == nw)].iterrows():
        r = d[(d["mode"] == "read") & (d.R == q.R) & (d.nocr == nr) & (d.n == q.n)]; w = d[(d["mode"] == "write") & (d.W == q.W) & (d.nocw == nw) & (d.n == q.n)]
        if len(r) and len(w): pts.setdefault(int(q.n), []).append(q.tau_ns / max(r.tau_ns.iloc[0], w.tau_ns.iloc[0]))
    return {k: float(np.median(v)) for k, v in pts.items()}
def xax(a, labels, xl):
    a.set_xticks(range(len(labels))); a.set_xticklabels(labels); a.tick_params(axis="x", length=0); a.grid(axis="x", visible=False)
    a.set_xlim(-0.55, len(labels) - 0.45); a.set_xlabel(xl, labelpad=1, fontsize=9)

fig = plt.figure(figsize=(7.1, 3.0))
g1 = fig.add_gridspec(1, 4, left=0.06, right=0.995, top=0.93, bottom=0.61, wspace=0.34)
for c, (mode, cb, cn, noc, sym, what) in enumerate([("read", "R", "nocr", 0, "\\tau_r", "read"), ("read", "R", "nocr", 1, "\\tau_r", "read"),
                                                     ("write", "W", "nocw", 0, "\\tau_w", "write"), ("write", "W", "nocw", 1, "\\tau_w", "write")]):
    a = fig.add_subplot(g1[0, c])
    for i, n in enumerate(NS):
        for j, (b, B) in enumerate([("n300", 1), ("p100a", 1), ("n300", 8), ("p100a", 8)]):
            v = tau(b, mode, cb, cn, noc, B, n); x = i + (j - 1.5) * 0.2
            a.bar(x, v, width=0.19, color=C[b][B], edgecolor="none")
            a.text(x, v + 35, f"{v:.0f}", ha="center", va="bottom", fontsize=5.2, rotation=90)
    xax(a, [str(n) for n in NS], "$n$"); a.set_ylim(0, 3000)
    a.set_ylabel(f"${sym}$ [ns]", fontsize=9, labelpad=1)
    ttl(a, f"({'abcd'[c]}) DRAM {what}, NoC{noc}")
    if c == 0:
        a.legend([Patch(color=C[b][B]) for b in BOARDS for B in (1, 8)], [f"{b}, $B_p$={B}" for b in BOARDS for B in (1, 8)],
                 ncol=2, loc="upper left", handlelength=0.9, columnspacing=0.6, borderaxespad=0.1, labelspacing=0.15)

g2 = fig.add_gridspec(1, 4, left=0.06, right=0.995, top=0.44, bottom=0.07, wspace=0.36, width_ratios=[1.7, 0.8, 0.95, 0.95])
a = fig.add_subplot(g2[0, 0]); K = {(b, nr, nw): kc(b, nr, nw) for b in BOARDS for nr, nw in ((0, 1), (1, 0))}
K21 = {"n300": {1: 1.14, 16: 1.17, 36: 1.33, 56: 1.52}, "p100a": {1: 1.15, 16: 1.14, 36: 1.17, 56: 1.24}}   # two reads per write, NoC0/NoC1 (np.sh)
combos = [("n300", 0, 1, C["n300"][8]), ("p100a", 0, 1, C["p100a"][8]), ("n300", 1, 0, C["n300"][1]), ("p100a", 1, 0, C["p100a"][1])]
H21 = {"n300": "///", "p100a": "///"}
for i, n in enumerate(NS):
    for j, (b, nr, nw, col) in enumerate(combos[:2] + [("n300", "2:1", None, C["n300"][8]), ("p100a", "2:1", None, C["p100a"][8])] + combos[2:]):
        x = i + (j - 2.5) * 0.155
        if nr == "2:1":
            v = K21[b].get(n, np.nan); a.bar(x, v - 1, bottom=1, width=0.14, color="white", edgecolor=col, hatch="//////", lw=0.5)
        else:
            v = K[(b, nr, nw)].get(n, np.nan); a.bar(x, v - 1, bottom=1, width=0.14, color=col, edgecolor="none")
        a.text(x, v + 0.006, f"{v:.2f}", ha="center", va="bottom", fontsize=3.8, rotation=90)
xax(a, [str(n) for n in NS], "$n$"); a.set_ylim(1.0, 1.72); a.set_ylabel("$k_{\\mathrm{copy}}$", fontsize=9, labelpad=1)
a.legend([Patch(color=c) for *_, c in combos[:2]] + [Patch(facecolor="white", edgecolor=C[b][8], hatch="//////", lw=0.5) for b in BOARDS] + [Patch(color=c) for *_, c in combos[2:]],
         [f"{b}, rd0/wr1" for b in BOARDS] + [f"{b}, rd0/wr1, 2:1" for b in BOARDS] + [f"{b}, rd1/wr0" for b in BOARDS],
         loc="upper left", borderaxespad=0.1, fontsize=5.0, handlelength=0.9, labelspacing=0.15, ncol=2, columnspacing=0.6)
ttl(a, "(e) concurrent read and write")

gap = {b: pd.read_csv(f"gap_tabela_{b}.csv") for b in BOARDS}
def q(b, plan, **kw): g = gap[b]; return g[(g.plan == plan) & np.logical_and.reduce([g[k] == v for k, v in kw.items()])]
def two(a, xs, vals, xl, yl, t):
    top = max(max(vals[b]) for b in BOARDS)
    for i in range(len(xs)):
        for j, b in enumerate(BOARDS):
            v = vals[b][i]; x = i + (j - 0.5) * 0.38
            a.bar(x, v, width=0.36, color=C[b][8], edgecolor="none"); a.text(x, v + top * 0.03, f"{v:.0f}", ha="center", va="bottom", fontsize=5.2, rotation=90)
    xax(a, xs, xl); a.set_ylim(0, top * 1.28); a.set_ylabel(yl, labelpad=1, fontsize=9); ttl(a, t)
c2c = {b: [q(b, "gapc2c", B=B, BLK=0, hop=1, noc=0).t_tile_ns.median() for B in (1, 4, 16)] for b in BOARDS}
mc = {b: q(b, "gapmc", rows=7).set_index(["k", "BLK"]).t_tile_ns for b in BOARDS}
data = {b: [(64 * mc[b][(k, 64)] - mc[b][(k, 1)]) / 63 for k in (1, 2, 4, 7)] for b in BOARDS}
sig = {b: [64 * (mc[b][(k, 1)] - mc[b][(k, 64)]) / 63 for k in (1, 2, 4, 7)] for b in BOARDS}
two(fig.add_subplot(g2[0, 1]), ["1", "4", "16"], c2c, "$B_{\\mathrm{c2c}}$", "$\\tau_{\\mathrm{c2c}}$ [ns]", "(f) core to core")
two(fig.add_subplot(g2[0, 2]), ["1", "2", "4", "7"], data, "$k$", "$\\tau_{\\mathrm{mc,data}}$ [ns]", "(g) multicast data")
two(fig.add_subplot(g2[0, 3]), ["1", "2", "4", "7"], sig, "$k$", "$t_{\\mathrm{sig}}$ [ns]", "(h) multicast signalling")
for ext, kw in (("png", dict(dpi=600)), ("pdf", {})): fig.savefig(OUT + "k_dm_whbh." + ext, bbox_inches="tight", pad_inches=0.02, **kw)
print("-> k_dm_whbh (compact)")
