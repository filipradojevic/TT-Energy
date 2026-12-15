#!/usr/bin/env python3
"""Comparison of the BLIND re-predictions (13 Dec 2026, ../slepa_predikcija/slepa_A.csv, slepa_BN.csv, made by readers that saw
only the paper's model section, the paper parameters and the kernel source) with the r30 validation measurements.
Same evaluation as poredi_r30val_final.py: E = pi0 T + Edyn, pi0 = a60_today(n) + beta (Tc - 60) from the floor runs of the
validation card on the same day; set A at the predicted T, sets B and N at the measured T.
Output: poredi_slepa_<b>.csv and a summary. Nothing in the predictions is changed here."""
import json
import numpy as np, pandas as pd

D = "../../data/r30val"; S = "../slepa_predikcija"
NB = {"n300": 64, "p100a": 110}


def load_sum(f, strip):
    d = pd.read_csv(f); it = d.run.str.extract(r"iters=(\d+)")[0].astype(int); p = d.path.str.split("/")
    k = p.str[1].str.replace(f"^{strip}", "", regex=True).str.replace("_s1$", "", regex=True)
    T_ms = d.algo_s / it * 1e3
    return pd.DataFrame(dict(kernel=k, cores=d.cores, T_ms=T_ms, E_mJ=d.avg_power_vi_w * T_ms, Tc=d.Tc))


def floor_today(b, beta):
    f = pd.concat([pd.read_csv(f"{D}/{ph}_{b}_trim.csv") for ph in ("floor", "floor_end")])
    f = f[(f.ts == 2) & (f.te == 1)]; f["a60"] = f.P_w - beta * (f.Tc - 60)
    g = f.groupby("cores").a60.median(); k = np.polyfit(g.index.values, g.values, 1)[0]
    return lambda n: float(np.interp(n, g.index.values, g.values)) if n <= g.index.max() else float(g.loc[g.index.max()] + k * (n - g.index.max()))


def rng(v):
    v = v.dropna()
    return f"{v.min():+6.1f} .. {v.max():+6.1f} % (|med| {v.abs().median():.1f}, <=10 %: {(v.abs() <= 10).sum()}/{len(v)})" if len(v) else "-"


pa = pd.read_csv(f"{S}/slepa_A.csv"); pbn = pd.read_csv(f"{S}/slepa_BN.csv")
for b in ("n300", "p100a"):
    beta = json.load(open(f"pod_final_beta_{b}.json"))["beta_W_per_C"]; a_today = floor_today(b, beta)
    out = []
    m = load_sum(f"{D}/binval_{b}_sazetak.csv", "bin_")
    g = m.groupby(["kernel", "cores"]).agg(T_meas=("T_ms", "median"), E_meas=("E_mJ", "median"), Tc=("Tc", "median")).reset_index()
    d = g.merge(pa[pa.board == b], on=["kernel", "cores"]); d["useT"] = "pred"; out.append(d)
    for s, f, strip in (("B", "ttnnval", "ttnn_"), ("N", "valn", "nv_")):
        m = load_sum(f"{D}/{f}_{b}_sazetak.csv", strip)
        g = m.groupby("kernel").agg(T_meas=("T_ms", "median"), E_meas=("E_mJ", "median"), Tc=("Tc", "median"), cores_meas=("cores", "median")).reset_index()
        p = pbn[(pbn.board == b) & (pbn.set == s)]
        d = g.merge(p, on="kernel"); d["useT"] = "meas"; out.append(d)
    d = pd.concat(out, ignore_index=True)
    d["pi0"] = [a_today(n) + beta * (tc - 60) for n, tc in zip(d.cores, d.Tc)]
    T = np.where(d.useT == "pred", d.T_pred_ms, d.T_meas)
    d["errE"] = ((d.pi0 * T + d.Edyn_mJ) / d.E_meas - 1) * 100
    d["errE_Tm"] = ((d.pi0 * d.T_meas + d.Edyn_mJ) / d.E_meas - 1) * 100
    d["errT"] = (d.T_pred_ms / d.T_meas - 1) * 100
    d["dyn_meas"] = d.E_meas - d.pi0 * d.T_meas
    d["errDyn"] = (d.Edyn_mJ / d.dyn_meas - 1) * 100
    d["dyn_share"] = d.dyn_meas / d.E_meas * 100
    d.round(4).to_csv(f"poredi_slepa_{b}.csv", index=False)
    print(f"\n===== {b}")
    for s, x in d.groupby("set", sort=False):
        print(f" set {s} ({len(x)}): T {rng(x.errT)}\n            E {rng(x.errE)}\n            E_dyn {rng(x.errDyn)}")
    bad = d[d.errE.abs() > 10]
    if len(bad): print(bad[["set", "kernel", "cores", "errT", "errE", "errDyn", "dyn_share"]].round(1).to_string(index=False))
