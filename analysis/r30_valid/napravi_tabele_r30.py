#!/usr/bin/env python3
"""Builds the old-format parameter tables that predict_val_paper_tsync / provera_v2 / provera_n read, from the r30 (30 s) ttem
parameters (both boards, new beta). Rows without a new value keep the old value and are listed in tabele_r30_log.txt."""
import re, numpy as np, pandas as pd
P = {"n300": ("../r30_obe/params_n300_all_n16_beta_novi.csv", "../r30_obe/params_n300_add_n56_beta_novi.csv"),
     "p100a": ("../r30_p100a/params_all_n16_beta_novi.csv", "../r30_p100a/params_add_n56_beta_novi.csv")}
log = []
for b, (f16, f56) in P.items():
    p = pd.concat([pd.read_csv(f16), pd.read_csv(f56)]); p = p[~p.param.str.contains("check")]
    v = {(re.sub(r" \[.*\]$", "", r.param), int(r.n)): r for r in p.itertuples()}
    g = lambda k, n=16: float(v[(k, n)].value)
    L = pd.read_csv(f"../lad_tabela_{b}.csv"); kept = []
    for i, r in L.iterrows():
        c, n = r.const, int(r.n); key = None
        if c == "step": key = None
        elif c in ("unpack", "pack"): key = f"eps_{c}"
        elif c.startswith(("sfpu:", "fpu:")): key = "eps_" + c.split(":")[1]
        elif c.startswith("mac:"): key = "eps_MAC " + c.split(":")[1]
        if c == "step":
            L.at[i, "value"] = 0.0 if n == 56 else g("eps_step", n) if ("eps_step", n) in v else r.value   # eps_sync: below resolution -> 0
            if n == 56: log.append(f"{b} lad step n=56 (eps_sync) -> 0 (paper: below telemetry resolution)")
        elif key and (key, n) in v: L.at[i, "value"] = g(key, n); L.at[i, "sd"] = float(v[(key, n)].sd)
        else: kept.append(f"{c}@{n}")
        if n == 16 and c == "step": L.at[i, "t_ns"] = g("t_step lad_s0")
        if n == 16 and c == "unpack": L.at[i, "t_ns"] = g("t_step lad_c")
        if n == 16 and c == "pack": L.at[i, "t_ns"] = g("t_step lad_cp")
    L.to_csv(f"lad_tabela_{b}.csv", index=False); log.append(f"{b} lad: old value kept for {kept}")
    O = pd.read_csv(f"../opcal_tabela_{b}.csv")
    for op in ("unpack", "pack"):
        m = (O.op == op) & (O.cores == 16); O.loc[m, "t_op_ns_med"] = g(f"t_{op}")
    O.to_csv(f"opcal_tabela_{b}.csv", index=False)
    G = pd.read_csv(f"../gelu2_tabela_{b}.csv"); G.loc[G.key == "opf_geluacc", "t_A16"] = g("t_gelu_acc")
    G.to_csv(f"gelu2_tabela_{b}.csv", index=False); log.append(f"{b} gelu2: opf_geluacc new; opf_copy kept OLD = {float(G[G.key=='opf_copy'].t_A16.iloc[0]):.2f} ns")
    B = pd.read_csv(f"../lad_tabela_{b}.csv").query("n==16").set_index("const")
    tsync = g("t_step lad_cp") - max(g("t_unpack"), g("t_pack")); log.append(f"{b} t_sync check = {tsync:.2f} ns")
open("tabele_r30_log.txt", "w").write("\n".join(log) + "\n"); print("\n".join(log))
