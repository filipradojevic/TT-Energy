#!/usr/bin/env python3
"""Set A (binary DRAM kernels) re-predicted with k_copy for TWO reads per write (13 Dec 2026, after the validation runs).

The locked predictor (provera_v2.py, sha256 12fb2eed...) uses B.kcopy(n) = median over all dmcal copy variants, which are
one-tile-read-per-tile-written variants (1:1, 8:8, 32:32, and "R=2 W=1" = 2 read requests per barrier, still 1:1 tiles).
Binary kernels read two tiles per tile written, so the model (Eq. 10: k_copy depends on N_r/N_w) calls for k_copy(2:1),
which was measured on 18 Nov 2026 with the dmcal kernel in "two" mode (reader reads 2 tiles per output tile, no compute),
on the cards of the earlier parameter campaigns (n300, p100a), before any validation run, and is plotted in Fig. 4e (hatched bars):
    k_copy(2:1) = tau(two copy) / (2 * tau_r(R=2))
    n300: 1x1 1.310/(2*0.574)=1.14, 2x2 0.338/(2*0.149)=1.13, 4x4 0.098/(2*0.042)=1.17, 6x6 0.061/(2*0.023)=1.33, 8x7 0.061/(2*0.020)=1.52
    p100a: 1x1 1.039/(2*0.451)=1.15, 4x4 0.066/(2*0.029)=1.14, 6x6 0.138/(2*0.059)=1.17, 8x7 0.129/(2*0.052)=1.24
Everything else (tau_r, tau_w, compute times, dynamic energy, constant power) is exactly the locked prediction; the script
asserts that the unpatched predictor reproduces the locked file before patching.
Output: predikcija_k21_<b>.csv (same columns as predikcija_provera_v2_<b>.csv, set A only). Not a locked prediction."""
import numpy as np, pandas as pd
import provera_v2 as V2

K21 = {"n300": {1: 1.14, 4: 1.13, 16: 1.17, 36: 1.33, 56: 1.52}, "p100a": {1: 1.15, 16: 1.14, 36: 1.17, 56: 1.24}}

for b in ("n300", "p100a"):
    locked = pd.read_csv(f"predikcija_provera_v2_{b}.csv"); locked = locked[locked.set == "A"]
    base = pd.DataFrame(V2.predict_rows(b)); base = base[base.set == "A"]
    chk = base.merge(locked, on=["kernel", "cores"], suffixes=("", "_L"))
    assert len(chk) == 70 and (chk.T_pred_ms / chk.T_pred_ms_L - 1).abs().max() < 1e-5, "predictor does not reproduce the locked file"
    ns = sorted(K21[b]); ks = [K21[b][n] for n in ns]
    orig = V2.P(b).B.__class__.kcopy
    V2.P(b).B.__class__.kcopy = lambda self, n, nr=0, nw=1, _b=b: float(np.interp(n, ns, ks))
    try:
        new = pd.DataFrame(V2.predict_rows(b)); new = new[new.set == "A"]
    finally:
        V2.P(b).B.__class__.kcopy = orig
    new.to_csv(f"predikcija_k21_{b}.csv", index=False)
    m = new.merge(locked, on=["kernel", "cores"], suffixes=("", "_L"))
    print(b, "T_new/T_locked at n=1,16,36,56:",
          [round(float(m[m.cores == n].T_pred_ms.iloc[0] / m[m.cores == n].T_pred_ms_L.iloc[0]), 3) for n in (1, 16, 36, 56)],
          "| Edyn unchanged:", bool((m.Edyn_mJ == m.Edyn_mJ_L).all()), "| limits:", new.limit.value_counts().to_dict())
