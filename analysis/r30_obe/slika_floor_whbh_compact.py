#!/usr/bin/env python3
"""Compact variant of k_floor_whbh (as in paper_pre_skracivanje.tex): (a) a(n)-a(1) vs n, (b) pi0 - a(n) vs T_chip with beta fit.
r30 data (30 s intervals), T_ref = 45 C. Output: fig/k_floor_whbh_compact.{png,pdf}"""
TREF = 45
import json, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral"], "mathtext.fontset": "stix", "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#b8b8b8",
                     "grid.linestyle": (0, (4, 3)), "grid.linewidth": 0.5, "axes.axisbelow": True, "legend.frameon": False})
B = {"n300": ("#c4708f", "Wormhole n300"), "p100a": ("#3f4b5c", "Blackhole p100a")}
fig, ax = plt.subplots(2, 1, figsize=(3.45, 2.95), gridspec_kw=dict(hspace=0.42))
for b, (c, lab) in B.items():
    f = pd.read_csv(f"pod_final_{b}.csv"); t = f[f.d == "opf_base_k32"].sort_values("n"); bj = json.load(open(f"pod_final_beta_{b}.json"))
    beta = bj["beta_W_per_C"]; a0, k = np.polyfit(t.n, t.a60, 1)[::-1]
    ax[0].errorbar(t.n, t.a60 - t.a60.iloc[0], yerr=t.sd, color=c, marker="o", ms=4, lw=0, elinewidth=0.8, capsize=2, mec="white", mew=0.5)
    xx = np.linspace(0, 58, 20); ax[0].plot(xx, k * (xx - 1), color=c, lw=1.1, ls=(0, (4, 3)))
    r = pd.read_csv(f"pod_all_runs_{b}.csv"); fit = {(d, n): v for d, n, v in zip(*f[["d", "n", "a60"]].values.T)}
    r = r[[(d, n) in fit for d, n in zip(r.d, r.n)]]
    res = r.P - [fit[(d, n)] - beta * (60 - TREF) for d, n in zip(r.d, r.n)]   # P minus a(n) at TREF
    ax[1].scatter(r.Tc, res, s=7, color=c, alpha=0.5, lw=0)
    x2 = np.linspace(r.Tc.min() - 0.5, r.Tc.max() + 0.5, 10); ax[1].plot(x2, beta * (x2 - TREF), color=c, lw=1.3)
    print(b, "beta", beta, "Tc", r.Tc.min(), r.Tc.max(), "slope/core mW", 1e3 * k)
ax[0].set_xticks([1, 8, 16, 24, 32, 40, 48, 56]); ax[0].set_xlim(-1, 58); ax[0].set_xlabel("$n$", labelpad=1); ax[0].set_ylabel("$a(n)-a(1)$ [W]")
H = [Line2D([], [], color=c, marker="o", ms=4.5, lw=1.3) for c, _ in B.values()]
ax[0].legend(H, [l for _, l in B.values()], loc="upper left", fontsize=8, handlelength=2.0)
ax[1].set_xlabel("$T_{\\mathrm{chip}}$ [°C]", labelpad=1); ax[1].set_ylabel("$\\pi_0-a(n)$ [W]")
for a, s in zip(ax, "ab"): a.text(-0.0, 1.06, f"({s})", transform=a.transAxes, fontweight="bold", fontsize=9, va="bottom")
for ext, kw in (("png", dict(dpi=600)), ("pdf", {})): fig.savefig(f"fig/k_floor_whbh_compact.{ext}", bbox_inches="tight", pad_inches=0.02, **kw)
print("ok")
