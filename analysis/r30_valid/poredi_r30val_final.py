#!/usr/bin/env python3
"""r30 validation (12 Dec 2026): measured runs (10 Dec, validation cards: one p100a, one n300 in a four-card host, 30 s intervals, 5 s trim)
versus the predictions LOCKED on 10 Dec 09:51 (predikcija_provera_v2_<b>.csv: sets A, B; predikcija_provera_n_<b>.csv: set N).
Predictions are not changed. The constant power is a property of the card: the validation cards differ from the parameter cards
(p100a and n300 parameter cards), so the energy is evaluated (1) with the locked a60(n) and (2) with a60(n) of the SAME card measured on the same day
(floor runs at the start and end of the chain; their intervals were too short for the 5 s trim, so the power is recomputed from the
raw telemetry with 2 s / 1 s trim, floor_trim.py; the reference kernel has almost no dynamic power, so the filter lag is irrelevant).
TT-NN core counts: set B runs on the full TT-NN grid (p100a 11x10 = 110, n300 8x8 = 64 assumed as on the n300 parameter card), set N as locked.
Usage: python3 poredi_r30val.py  -> poredi_r30val_<b>.csv + summary
VARIANT poredi_r30val_k21.py: set A from predikcija_k21_<b>.csv (k_copy 2:1, see predikcija_k21.py); sets B, N unchanged.
VARIANT poredi_r30val_final.py (13 Dec): as k21, plus set B broadcast col / scalar (add_col, add_scal, mul_col, mul_scal): the locked
predictor counted operand b as a full tensor read from DRAM (2 reads per output tile); TT-NN binary_ng reads the b tile once per tile
row (col, reader_interleaved_col_bcast.cpp) or once per core (scalar). Dynamic energy corrected by the DRAM read energy of the b reads
that do not happen; no parameter changed.
Set N matmul (13 Dec): eps_MAC is measured with matmul_tiles (lad_compute.cpp, one output tile per call: 2 operand tile unpacks per
tile MAC, so eps_MAC contains them). TT-NN matmul_block with out_subblock 2x4 (ct = 4 >= rt = 2, reuse_a in
llk_unpack_AB_matmul.h) unpacks rt (1 + ct) tiles per rt ct tile MACs = 1 + 1/ct = 1.25. Dynamic energy corrected by
(2 - 1.25) x tile MACs x 1024 x eps_unpack (existing parameter). Pack / reload counts of the partial-result spill were checked
against bmm_large_block_zm_fused_bias_activation.cpp (packer_l1_acc off: nb packs, nb - 1 reloads) and are unchanged.
Set B matmul (13 Dec, p100a; n300 stays excluded): the locked row had no multicast, spill, operand reuse or padding term. The
program config TT-NN chooses was derived from create_simple_matmul_program_config (tt-metal 1dca802d33; all DRAM interleaved,
not narrow -> 2D mcast): grid 11 x 10, in0_block_w = 1 (Kt = 32 not divisible by 11), per_core 13 x 24 (CBs 1.43 MB < 1.46 MB
of L1), subblock 1 x 8 (get_matmul_subblock_params); edge cores compute padded blocks (compute args are compile-time, uniform).
Its dynamic energy is computed with the SAME function as set N (mm_edyn; it reproduces the corrected set N values exactly).
Output: poredi_r30val_final_<b>.csv"""
import sys; sys.path.insert(0, "../../faza10_novi/predikcija")
import provera_v2 as V2
import json
import numpy as np, pandas as pd

D = "../../data/r30val"
NB = {"n300": 64, "p100a": 110}                     # set B: cores of the full TT-NN grid


def mm_edyn(b, Mt, Nt, Kt, R, C, pM, pN, w, sh, sw):
    """2D-mcast TT-NN matmul (HiFi4), packer_l1_acc off: per computed output tile nb packs and nb - 1 reloads; operand unpacks
    rt (1 + ct) per rt ct tile MACs (eps_MAC was measured with 2); computed tiles include edge padding R pM x C pN. mJ."""
    import provera_v3 as V3
    B = V3.M(b).B; es = V2.P(b).eps_sync; EL, S = 1024, 2048
    nb = Kt // w; sub = sh * sw; ct = max(sh, sw)
    Nc = R * pM * C * pN
    Ecomp = Nc * EL * (Kt * 32 * B.e("mac:HiFi4") + nb * B.e_pack + (nb - 1) * B.e_unpack) - (2 - (1 + 1 / ct)) * Nc * Kt * EL * B.e_unpack
    Q = {"r": (Mt * Kt + Kt * Nt) * S, "mc": (Mt * Kt * (C - 1) + Kt * Nt * (R - 1)) * S, "w": Mt * Nt * S}
    return (Nc * nb / sub * es + Ecomp + sum(Q[p] * B.eps[p] for p in Q)) * 1e-9


def load_sum(f, strip):
    d = pd.read_csv(f); it = d.run.str.extract(r"iters=(\d+)")[0].astype(int); p = d.path.str.split("/")
    k = p.str[1].str.replace(f"^{strip}", "", regex=True).str.replace("_s1$", "", regex=True)
    # E = T * mean power over the RETAINED interval (paper protocol); energy_j_vi covers only the retained 20 s of the ~30 s interval
    T_ms = d.algo_s / it * 1e3
    return pd.DataFrame(dict(kernel=k, grid=p.str[2], rep=p.str[0], cores=d.cores, T_ms=T_ms, E_mJ=d.avg_power_vi_w * T_ms, Tc=d.Tc))


def floor_today(b, beta):
    f = pd.concat([pd.read_csv(f"{D}/{ph}_{b}_trim.csv") for ph in ("floor", "floor_end")])
    f = f[(f.ts == 2) & (f.te == 1)]
    f["a60"] = f.P_w - beta * (f.Tc - 60)
    g = f.groupby("cores").a60.median()
    k, c = np.polyfit(g.index.values, g.values, 1)
    return g, (lambda n: float(np.interp(n, g.index.values, g.values)) if n <= g.index.max() else float(g.loc[g.index.max()] + k * (n - g.index.max()))), k


def rng(v):
    v = v.dropna()
    return f"{v.min():+5.1f} .. {v.max():+5.1f} % (|med| {v.abs().median():.1f}, <=10 %: {(v.abs() <= 10).sum()}/{len(v)})"


for b in ("n300", "p100a"):
    beta = json.load(open(f"pod_final_beta_{b}.json"))["beta_W_per_C"]
    pf = pd.read_csv(f"pod_final_{b}.csv"); pf = pf[pf.d == "opf_base_k32"].set_index("n").a60
    a_lock = lambda n: float(np.interp(n, pf.index.values, pf.values)) if n <= 56 else float(pf.loc[56] + np.polyfit(pf.index, pf.values, 1)[0] * (n - 56))
    g, a_today, k = floor_today(b, beta)
    print(f"\n===== {b}: beta {beta:.3f} W/C; a60 today vs locked [W]: " +
          ", ".join(f"n={n}: {g[n]:.2f}/{pf[n]:.2f}" for n in (1, 16, 56)) + f"; today slope {k*1e3:.1f} mW/core")
    pr = pd.read_csv(f"predikcija_provera_v2_{b}.csv"); pr = pd.concat([pd.read_csv(f"predikcija_k21_{b}.csv"), pr[pr.set != "A"]], ignore_index=True)
    H, W = 4096, 8192; ELB = H * W; NT = ELB // 1024; Ht = H // 32; er = V2.P(b).er
    for kern, rb in (("add_col", (Ht + NB[b]) / NT), ("mul_col", (Ht + NB[b]) / NT), ("add_scal", NB[b] / NT), ("mul_scal", NB[b] / NT)):
        i = (pr.set == "B") & (pr.kernel == kern)
        pr.loc[i, "Edyn_mJ"] -= ELB * 2 * er * (1 - rb) * 1e-9          # bytes x pJ/B -> mJ
    if b == "p100a":                                                      # set B matmul, TT-NN auto config (see docstring)
        pr.loc[(pr.set == "B") & (pr.kernel == "matmul"), "Edyn_mJ"] = mm_edyn(b, 128, 256, 32, 10, 11, 13, 24, 1, 1, 8)
    pn = pd.read_csv(f"predikcija_provera_n_{b}.csv")
    ct, rt, n_tmac = 4, 2, 64 * 64 * 64                                   # subblock 2x4; Mt Nt Kt tile MACs
    i = pn.kernel.str.startswith("matmul_")
    pn.loc[i, "Edyn_mJ"] -= (2 - rt * (1 + ct) / (rt * ct)) * n_tmac * 1024 * V2.P(b).B.e_unpack * 1e-9   # pJ -> mJ
    out = []
    # set A: binary DRAM kernels, 1-56 cores: time and energy at predicted T
    m = load_sum(f"{D}/binval_{b}_sazetak.csv", "bin_")
    gm = m.groupby(["kernel", "grid", "cores"]).agg(T_meas=("T_ms", "median"), E_meas=("E_mJ", "median"), Tc=("Tc", "median"), reps=("T_ms", "size")).reset_index()
    d = gm.merge(pr[pr.set == "A"], on=["kernel", "cores"]); d["n_floor"] = d.cores; d["useT"] = "pred"; out.append(d)
    # set B: 26 TT-NN ops on DRAM, energy at measured T, full TT-NN grid
    m = load_sum(f"{D}/ttnnval_{b}_sazetak.csv", "ttnn_")
    gm = m.groupby(["kernel"]).agg(T_meas=("T_ms", "median"), E_meas=("E_mJ", "median"), Tc=("Tc", "median"), reps=("T_ms", "size")).reset_index()
    d = gm.merge(pr[pr.set == "B"].drop(columns=["cores"]), on="kernel"); d["cores"] = NB[b]; d["n_floor"] = NB[b]; d["useT"] = "meas"; out.append(d)
    # set N: 14 TT-NN FPU / matmul ops (256 tiles per core), energy at measured T, cores as locked
    m = load_sum(f"{D}/valn_{b}_sazetak.csv", "nv_")
    gm = m.groupby(["kernel"]).agg(T_meas=("T_ms", "median"), E_meas=("E_mJ", "median"), Tc=("Tc", "median"), reps=("T_ms", "size")).reset_index()
    d = gm.merge(pn, on="kernel"); d["n_floor"] = d.cores; d["useT"] = "meas"; out.append(d)
    d = pd.concat(out, ignore_index=True)
    d["a60_today"] = [a_today(n) for n in d.n_floor]; d["a60_lockn"] = [a_lock(n) for n in d.n_floor]
    T = np.where(d.useT == "pred", d.T_pred_ms, d.T_meas)
    for tag, a in (("lock", d.a60_lockn), ("today", d.a60_today)):
        pi0 = a + beta * (d.Tc - 60)
        d[f"errE_{tag}"] = ((pi0 * T + d.Edyn_mJ) / d.E_meas - 1) * 100
        d[f"errE_Tm_{tag}"] = ((pi0 * d.T_meas + d.Edyn_mJ) / d.E_meas - 1) * 100
    d["errT"] = (d.T_pred_ms / d.T_meas - 1) * 100
    d["Edyn_share"] = d.Edyn_mJ / d.E_meas * 100
    cols = ["set", "kernel", "grid", "cores", "n_floor", "reps", "limit", "T_pred_ms", "T_meas", "errT", "E_meas", "Edyn_share", "Tc",
            "a60_lockn", "a60_today", "errE_lock", "errE_today", "errE_Tm_lock", "errE_Tm_today"]
    d[[c for c in cols if c in d]].round(4).to_csv(f"poredi_r30val_final_{b}.csv", index=False)
    for s, x in d.groupby("set", sort=False):
        print(f"{b} set {s}: {len(x)} pts")
        print(f"   time                     : {rng(x.errT)}")
        print(f"   energy (A: pred T; B,N: meas T), today floor : {rng(x.errE_today)}")
        print(f"   energy, locked floor                         : {rng(x.errE_lock)}")
        if s == "A": print(f"   energy @ meas T, today floor : {rng(x.errE_Tm_today)}")
    bad = d[d.errE_today.abs() > 10]
    if len(bad): print("   |errE_today| > 10 %:\n" + bad[["set", "kernel", "grid", "errT", "errE_today", "errE_lock", "Edyn_share"]].round(1).to_string(index=False))
