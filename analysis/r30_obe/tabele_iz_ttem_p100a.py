#!/usr/bin/env python3
"""Converts the ttem extract (all_n16, 16 cores) into the table formats the paper's figure scripts read:
lad_tabela_p100a.csv (const, n, value), valops_tabela_p100a.csv and gelu2_tabela_p100a.csv (key, t_A16)."""
import pandas as pd
p = pd.read_csv("../r30_p100a/params_all_n16_beta_novi.csv"); p = p[p.n == 16].set_index("param").value
SF = "abs relu gelu gelu_acc square tanh recip exp log sqrt sigmoid silu tc_bf16_u16".split()
FP = "add sub mul badd_row badd_col badd_scal bmul_row bmul_col bmul_scal rsum_row rsum_col rsum_scal rmax_row transpose".split()
FID = ["LoFi", "HiFi2", "HiFi3", "HiFi4"]
L = [("unpack", p["eps_unpack [pJ/el]"]), ("pack", p["eps_pack [pJ/el]"])]
L += [(f"sfpu:{o}", p[f"eps_{o} [pJ/el]"]) for o in SF] + [(f"fpu:{o}", p[f"eps_{o} [pJ/el]"]) for o in FP]
L += [(f"mac:{f}", p[f"eps_MAC {f} [pJ/MAC]"]) for f in FID]
pd.DataFrame([dict(const=k, n=16, value=v) for k, v in L]).to_csv("lad_tabela_p100a.csv", index=False)
V = [(f"opf_{o}", p[f"t_{o} [ns/tile]"]) for o in SF + FP if o != "gelu_acc"] + [(f"opf_matmul{f}", p[f"t_op matmul {f} [ns/tile]"]) for f in FID]
pd.DataFrame([dict(key=k, t_A16=v) for k, v in V]).to_csv("valops_tabela_p100a.csv", index=False)
pd.DataFrame([dict(key="opf_geluacc", t_A16=p["t_gelu_acc [ns/tile]"])]).to_csv("gelu2_tabela_p100a.csv", index=False)
print("ok", len(L), len(V))
