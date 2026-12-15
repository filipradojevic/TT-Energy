#!/usr/bin/env python3
"""Set N (5 Dec 2026): validation of the Fig. 5 operations that were not yet validated, on real TT-NN kernels (device code unchanged).

Parameters = the paper's (Board of predict_val_paper_tsync: t_sync, t_unpack, t_pack, tau_r/tau_w/k_copy, tau_mc, eps_r/w/mc,
eps_unpack/eps_pack, eps_sync; Fig. 5: t_op = valops t_A16, eps_op / eps_MAC = lad n = 16). Static power pi0 = a60(n) + beta (Tc - 60)
from the floor runs of the SAME card (as provera_v4). Per-call trace overhead t_call as in sets C / C2.
Paper equations: t_tile = max{k_copy max(t_r, t_w), t_comp},  t_comp = (N_sync / N) t_sync + max{t_unpack, t_math, t_pack},
E = pi0 T + N_sync eps_sync + sum_s W_s eps_s + sum_p Q_p eps_p.

Kernels (structure read from the TT-NN source on the server, 5 Dec; grid restricted to 8x7 by TT_METAL_CORE_GRID_OVERRIDE_TODEPRECATE):
  bc_{add,mul}_row   ttnn.bcast dim H, a width-sharded (1,1,2048,7168) on 8x7: Ht = 64, Wt = 4 per core (256 tiles),
                     bcast_h_sharded_optimised: 8 tiles per DST acquire (h_blk = 8), add/mul_tiles_bcast<ROW> + pack per tile;
                     b (one tile row) read from DRAM once per core (4 tiles, one barrier).
  bc_{add,mul}_scal  ttnn.bcast dim HW, a height-sharded (1,1,14336,1024): 256 tiles per core, bcast_hw (eltwise_chain, 1 tile per
                     acquire), b = one tile read once (BCAST_SCALAR).
  bc_{add,mul}_col   ttnn.bcast dim W: no sharded path in TT-NN -> DRAM interleaved (1,1,2048,7168), 56 cores x 4 columns x 64 rows.
                     Reader: per row 1 b tile + 4 a tiles, one barrier per tile (N_r = 1.25, B_r = 1, NoC0); writer one tile per
                     barrier (B_w = 1, NoC1); compute 1 tile per acquire.  -> DRAM-bound, eps_op is a small part of E.
  sum_row / max_row  ttnn.sum / ttnn.max dim -1, height-sharded (1,1,14336,1024): per row of Wt = 32 tiles one acquire, 32 reduce_tile,
                     one pack (HiFi4, fp32 dest off).
  sum_col            ttnn.sum dim -2, width-sharded (1,1,2048,7168): chunk = 1 column, per column one acquire, Ht = 64 reduce_tile, one pack.
  transpose          ttnn.transpose(-2,-1), height-sharded (1,1,14336,1024): per tile acquire, transpose_tile, pack (transpose_wh_sharded).
  matmul_<fid>       ttnn.matmul, 2D multicast (MatmulMultiCoreReuseMultiCast), grid 4x4, M = N = K = 2048 (Kt = 64), in0_block_w = 4
                     (nb = 16 K blocks), per core 16x16 output tiles, subblock 2x4, DRAM interleaved, fp32 dest off, packer_l1_acc off
                     (partials packed and reloaded with copy_tile, as in the mmc kernel). Unlike mmc, TT-NN reads and multicasts
                     in0 on RISCV_1 / NoC1 (in0_sender) and in1 on RISCV_0 / NoC0, which also writes the output (in1_sender_writer):
                     the two paths run in parallel -> t_r = in0 path, t_w = in1 path + output writes (corner core, busiest).
  sum_scal is NOT in the set: TT-NN decomposes a HW reduction into a W and an H reduction (REDUCE_SCALAR is never issued).

Usage: provera_n.py predict <board>    -> predikcija_provera_n_<board>.csv + PREDIKCIJA_PROVERA_N_<board>_sha256.txt (lock)
       provera_n.py compare <board> <summary.csv>"""
import datetime, hashlib, math, sys
import numpy as np, pandas as pd
import provera_v2 as V2
import provera_v3 as V3
import provera_v4 as V4

FLOOR = {"n300": "../data/w01/podw01_n300_sazetak.csv", "p100a": "../data/pv4/pod_p100a_sazetak.csv"}   # cards of the 5 Dec validation (used by compare only)
S_TILE, EL = 2048, 1024
FIDS = ("LoFi", "HiFi2", "HiFi3", "HiFi4")


def floor_r30(b):
    """r30 (30 s) constant power of the parameter card: a60(n) of opf_base_k32 and the new beta (pod_final.py)."""
    import json
    f = pd.read_csv(f"pod_final_{b}.csv"); f = f[f.d == "opf_base_k32"].set_index("n").a60
    beta = json.load(open(f"pod_final_beta_{b}.json"))["beta_W_per_C"]
    return (lambda n: float(np.interp(n, f.index.values, f.values))), beta, f


def predict_rows(b):
    a60, beta, fl = floor_r30(b)   # r30: floor of the parameter card; compare_slope uses the floor measured on the validation day
    m3 = V3.M(b); B = m3.B; t_call = m3.t_call; eps_sync = V2.P(b).eps_sync
    V = pd.read_csv(f"valops_tabela_{b}.csv").set_index("key").t_A16
    G = pd.read_csv(f"gelu2_tabela_{b}.csv").set_index("key").t_A16
    top = lambda k: float(V[k]); t_copy = float(G["opf_copy"])
    tu, tp, ts = B.t_unpack, B.t_pack, B.t_sync
    rows = []

    def row(kernel, grid, n, tpc, t_read, t_write, kc, t_comp, Nsync, Ecomp_pJ, Q, src):
        """tpc: output (or input, for reductions) tiles per core; t_*: ns per such tile; Ecomp_pJ, Q (bytes): whole call."""
        tt = max(kc * max(t_read, t_write), t_comp)
        lim = "compute" if t_comp >= kc * max(t_read, t_write) else ("read" if t_read >= t_write else "write")
        Emove = sum(Q[p] * B.eps[p] for p in Q)
        Edyn = (Nsync * eps_sync + Ecomp_pJ + Emove) * 1e-12
        rows.append(dict(board=b, set="N", kernel=kernel, grid=grid, cores=n, tiles_per_core=tpc, t_read_ns=t_read, t_write_ns=t_write,
                         k_copy=kc, t_comp_ns=t_comp, t_tile_ns=tt, limit=lim, T_pred_ms=tt * tpc * 1e-6 + t_call, t_call_ms=t_call,
                         Esync_mJ=Nsync * eps_sync * 1e-9, Ecomp_mJ=Ecomp_pJ * 1e-9, Emove_mJ=Emove * 1e-9, Edyn_mJ=Edyn * 1e3,
                         a60_W=a60(n), beta=beta, src=src))

    n, tpc = 56, 256; N = n * tpc
    for op in ("add", "mul"):
        k = f"b{op}_row"; hb = 8                                                      # bcast row, sharded, 8 tiles per acquire
        tc = ts / hb + max(tu, top(f"opf_{k}"), tp)
        row(f"bc_{op}_row", "8x7", n, tpc, 0, 0, 1.0, tc, N / hb, N * EL * (B.e(f"fpu:{k}") + B.e_pack),
            {"r": n * 4 * S_TILE}, f"t_op opf_{k}, eps fpu:{k}")
        k = f"b{op}_scal"                                                             # bcast scalar, sharded, 1 tile per acquire
        tc = ts + max(tu, top(f"opf_{k}"), tp)
        row(f"bc_{op}_scal", "8x7", n, tpc, 0, 0, 1.0, tc, N, N * EL * (B.e(f"fpu:{k}") + B.e_pack),
            {"r": n * S_TILE}, f"t_op opf_{k}, eps fpu:{k}")
        k = f"b{op}_col"                                                              # bcast col, DRAM interleaved
        tr = 1.25 * B.tau("read", 1, 0, n); tw = B.tau("write", 1, 1, n); kc = B.kcopy(n)
        tc = ts + max(tu, top(f"opf_{k}"), tp)
        row(f"bc_{op}_col", "8x7", n, tpc, tr, tw, kc, tc, N, N * EL * (B.e(f"fpu:{k}") + B.e_pack),
            {"r": 1.25 * N * S_TILE, "w": N * S_TILE}, f"t_op opf_{k}, eps fpu:{k}; DRAM B_r = B_w = 1")
    for kern, k, per in (("sum_row", "rsum_row", 32), ("max_row", "rmax_row", 32), ("sum_col", "rsum_col", 64)):
        # per INPUT tile: one reduce_tile; one acquire and one pack per `per` input tiles
        tc = ts / per + max(tu, top(f"opf_{k}"), tp / per)
        row(kern, "8x7", n, tpc, 0, 0, 1.0, tc, N / per, N * EL * B.e(f"fpu:{k}") + (N / per) * EL * B.e_pack, {},
            f"t_op opf_{k}, eps fpu:{k}")
    tc = ts + max(tu, top("opf_transpose"), tp)
    row("transpose", "8x7", n, tpc, 0, 0, 1.0, tc, N, N * EL * (B.e("fpu:transpose") + B.e_pack), {}, "t_op opf_transpose, eps fpu:transpose")

    # matmul: 2D multicast, 4x4, per core pM x pN = 16 x 16 output tiles, Kt = 64, in0_block_w = 4; corner core (sender of both)
    Mt = Nt = 64; Kt, w = 64, 4; nb = Kt // w; R = C = 4; n = R * C; pM, pN = Mt // R, Nt // C; sh, sw = 2, 4
    per = pM * pN; sub = sh * sw; N = Mt * Nt; k0, k1 = C - 1, R - 1; bA, bB = pM * w, pN * w
    t_read = nb * bA * (B.tau("read", bA, 1, n) + B.tau_mc(k0, bA)) / per                          # in0: RISCV_1, NoC1
    t_write = nb * bB * (B.tau("read", bB, 0, n) + B.tau_mc(k1, bB)) / per + B.tau("write", sub, 0, n)   # in1 + output: RISCV_0, NoC0
    Ns = nb / sub
    for fid in FIDS:
        t_comp = Ns * ts + max((nb - 1) * tu, Kt * top(f"opf_matmul{fid}") + (nb - 1) * t_copy, nb * tp)
        Ecomp = N * EL * (Kt * 32 * B.e(f"mac:{fid}") + nb * B.e_pack + (nb - 1) * B.e_unpack)
        Q = {"r": (Mt * Kt + Kt * Nt) * S_TILE, "mc": (Mt * Kt * k0 + Kt * Nt * k1) * S_TILE, "w": N * S_TILE}
        row(f"matmul_{fid}", "4x4", n, per, t_read, t_write, B.kcopy(n), t_comp, N * Ns, Ecomp, Q,
            f"t_inner opf_matmul{fid}, eps mac:{fid}")
    return pd.DataFrame(rows), fl, t_call


def compare(b, fs):
    pr = pd.read_csv(f"predikcija_provera_n_{b}.csv")
    a60, beta, _ = V4.floor_a60(b, FLOOR[b])
    mm = V3.load_sum(fs); mm["kernel"] = mm.kernel.str.replace("^nv_", "", regex=True)
    g = mm.groupby(["kernel", "grid"]).agg(T_meas_ms=("T_ms", "median"), E_meas_mJ=("E_mJ", "median"), Tc=("Tc", "median"),
                                           T_min=("T_ms", "min"), T_max=("T_ms", "max"), reps=("T_ms", "size"),
                                           aiclk=("aiclk_min", "min")).reset_index()
    d = g.merge(pr, on=["kernel", "grid"], how="inner")
    pi0 = d.a60_W + d.beta * (d.Tc - 60)
    d["E_pred_mJ"] = pi0 * d.T_pred_ms + d.Edyn_mJ
    d["errT"] = (d.T_pred_ms / d.T_meas_ms - 1) * 100
    d["errE"] = (d.E_pred_mJ / d.E_meas_mJ - 1) * 100
    d["errE_Tm"] = ((pi0 * d.T_meas_ms + d.Edyn_mJ) / d.E_meas_mJ - 1) * 100
    d["Edyn_share"] = d.Edyn_mJ / d.E_pred_mJ * 100
    d["spread_T"] = (d.T_max - d.T_min) / d.T_meas_ms * 100
    cols = ["board", "set", "kernel", "grid", "cores", "reps", "src", "limit", "t_comp_ns", "t_tile_ns", "T_pred_ms", "T_meas_ms", "spread_T",
            "errT", "E_pred_mJ", "E_meas_mJ", "errE", "errE_Tm", "Edyn_share", "Tc", "aiclk"]
    d = d[cols]; d.round(4).to_csv(f"provera_n_{b}.csv", index=False)
    return d


def compare_slope(b, fs256, fs128, floor_today):
    """Added 5 Dec after the 256-tile runs (predictions unchanged, same lock): (1) per-tile slope between 128 and 256 tiles per core,
    which removes the per-call overhead: dT/dtile vs locked t_tile_ns, d(E - pi0 T)/dtile vs locked Edyn per tile;
    (2) T and E of the 256-tile runs with the floor a60(n) measured TODAY on the same card (operating condition, like T_chip)."""
    pr = pd.read_csv(f"predikcija_provera_n_{b}.csv")
    _, beta, _ = V4.floor_a60(b, FLOOR[b])
    ft = pd.read_csv(floor_today); ft = ft[ft.path.str.contains("opf_base_k32")]
    ft["a60"] = ft.avg_power_vi_w - beta * (ft.Tc - 60); fl = ft.groupby("cores").a60.median()
    a60t = lambda n: float(np.interp(n, fl.index.values, fl.values))
    def load(fs, tag):
        m = V3.load_sum(fs); m["kernel"] = m.kernel.str.replace("^nv_", "", regex=True).str.replace("_s1$", "", regex=True)
        m["pi0"] = [a60t(n) + beta * (tc - 60) for n, tc in zip(m.cores, m.Tc)]; m["Ed"] = m.E_mJ - m.pi0 * m.T_ms
        return m.groupby("kernel").agg(**{f"T{tag}": ("T_ms", "median"), f"E{tag}": ("E_mJ", "median"), f"Ed{tag}": ("Ed", "median"),
                                          f"Tc{tag}": ("Tc", "median"), f"pi0{tag}": ("pi0", "median")}).reset_index()
    d = pr.merge(load(fs256, "256"), on="kernel", how="inner")
    if fs128: d = d.merge(load(fs128, "128"), on="kernel", how="left")
    N = d.cores * d.tiles_per_core
    d["E_pred_today"] = d.pi0256 * d.T_pred_ms + d.Edyn_mJ
    d["errT"] = (d.T_pred_ms / d.T256 - 1) * 100
    d["errE_today"] = (d.E_pred_today / d.E256 - 1) * 100
    d["errE_today_Tm"] = ((d.pi0256 * d.T256 + d.Edyn_mJ) / d.E256 - 1) * 100
    if fs128:
        dn = d.tiles_per_core / 2                                              # 128 tiles per core between the two runs
        d["slopeT_ns"] = (d.T256 - d.T128) / dn * 1e6
        d["errT_slope"] = (d.t_tile_ns / d.slopeT_ns - 1) * 100
        d["slopeEd_pJ"] = (d.Ed256 - d.Ed128) / (d.cores * dn) * 1e9            # dynamic energy per tile
        d["pred_Ed_pJ"] = d.Edyn_mJ / N * 1e9
        d["errEd_slope"] = (d.pred_Ed_pJ / d.slopeEd_pJ - 1) * 100
    d["a60_today"] = [a60t(n) for n in d.cores]; d["a60_lock"] = d.a60_W
    cols = [c for c in ["kernel", "grid", "limit", "t_tile_ns", "slopeT_ns", "errT_slope", "pred_Ed_pJ", "slopeEd_pJ", "errEd_slope", "T_pred_ms",
                        "T256", "errT", "E_pred_today", "E256", "errE_today", "errE_today_Tm", "a60_lock", "a60_today"] if c in d]
    d = d[cols]; d.round(4).to_csv(f"provera_n_slope_{b}.csv", index=False)
    return d, fl


if __name__ == "__main__":
    mode, b = sys.argv[1], sys.argv[2]
    pd.set_option("display.width", 250)
    if mode == "predict":
        df, fl, t_call = predict_rows(b)
        f = f"predikcija_provera_n_{b}.csv"; df.round(6).to_csv(f, index=False, lineterminator="\n")
        sha = lambda x: hashlib.sha256(open(x, "rb").read()).hexdigest()
        stamp = datetime.datetime.now().isoformat(timespec="seconds")
        open(f"PREDIKCIJA_PROVERA_N_{b}_sha256.txt", "w").write(f"{stamp}\n{f} sha256 {sha(f)}\nprovera_n.py sha256 {sha(__file__)}\n")
        print("floor a60:", fl.round(2).to_dict(), " t_call_ms", round(t_call, 5))
        print(df[["kernel", "grid", "cores", "tiles_per_core", "t_read_ns", "t_write_ns", "k_copy", "t_comp_ns", "t_tile_ns", "limit",
                  "T_pred_ms", "Edyn_mJ"]].round(3).to_string(index=False))
        print("locked", f, stamp, sha(f))
    elif mode == "slope":
        d, fl = compare_slope(b, sys.argv[3], sys.argv[4] if sys.argv[4] != "-" else None, sys.argv[5])
        print("floor today a60:", fl.round(2).to_dict()); print(d.round(1).to_string(index=False))
    else:
        d = compare(b, sys.argv[3])
        v = d.errT; e = d.errE
        print(f"{b} N {len(d)} kernels | time {v.min():+.1f} .. {v.max():+.1f} % (|med| {v.abs().median():.1f}) | "
              f"energy {e.min():+.1f} .. {e.max():+.1f} % (|med| {e.abs().median():.1f})")
        print(d[["kernel", "grid", "limit", "T_pred_ms", "T_meas_ms", "errT", "E_pred_mJ", "E_meas_mJ", "errE", "errE_Tm", "Edyn_share",
                 "spread_T", "aiclk"]].round(2).to_string(index=False))
