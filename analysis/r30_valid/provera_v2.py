#!/usr/bin/env python3
"""Validation of the paper model on real kernels that were NOT used to extract any parameter, for n300 and p100a.
Parameters = exactly the ones printed in the paper (same tables and Board class as predict_val_paper_tsync.py):
  a(n), beta (pod_final), t_sync/t_unpack/t_pack/t_op (lad, opcal, valops, gelu2), tau_r/tau_w/k_copy (dmcal),
  eps_unpack/eps_pack/eps_op/eps_MAC/eps_sync (lad), eps_r/eps_w (Table VI).
  eps_sync on the p100a is below the telemetry resolution ("--" in the paper) and is set to 0.
Sets (same kernels as the n300 check of 23 Oct, provera_rada.py):
  A  binary DRAM streaming, 32768 output tiles, 1-56 cores: absdiff, ttnn add/sub/mul (ex3), eltwise_binary (ex2).
     Reader NoC0 reads the A and B tile and waits once (N_r = 2, B_r = 2), writer NoC1 one tile per barrier (B_w = 1).
     Time and energy are predicted (Eqs. 5-11, 2-4, 12-19).
  B  26 ttnn operations on DRAM tensors 4096 x 8192, 56 cores: energy at the measured time (ttnn host dispatch not modelled).
  C  14 ttnn unary operations on height-sharded L1, 56 cores (TRACE replay): time and energy predicted.
  C2 ttnn add/subtract/multiply on sharded L1, 56 cores (multiply uses a different ttnn path, reported separately).
Usage:
  provera_v2.py predict <board>   -> predikcija_provera_v2_<board>.csv + PREDIKCIJA_PROVERA_V2_<board>_sha256.txt (lock)
  provera_v2.py compare <board>   -> provera_v2_<board>.csv + summary (raw data in ../data/{binarni|binval,ttnnval,ladttnn,ladttnnb}/<board>)"""
import csv, datetime, hashlib, math, re, sys
from pathlib import Path
import numpy as np, pandas as pd
import predict_val_paper_tsync as PV

S_TILE, EL = 2048, 1024
NS = [1, 2, 4, 6, 9, 12, 16, 20, 25, 30, 36, 42, 49, 56]
BIN = {"absdiff": ("sub", "abs"), "ttnn_add": ("add", None), "ttnn_sub": ("sub", None), "ttnn_mul": ("mul", None), "ebinary": ("add", None)}
SF = dict(exp="exp", log="log", sqrt="sqrt", relu="relu", gelu="gelu_acc", gelu_approx="gelu", tanh="tanh", sigmoid="sigmoid", silu="silu",
          abs="abs", square="square", reciprocal="recip", typecast_u16="tc_bf16_u16")
T_SF = dict(exp="opf_exp", log="opf_log", sqrt="opf_sqrt", relu="opf_relu", gelu_approx="opf_gelu", tanh="opf_tanh", sigmoid="opf_sigmoid",
            silu="opf_silu", abs="opf_abs", square="opf_square", reciprocal="opf_recip", typecast_u16="opf_tc_bf16_u16")
FP = dict(add="add", subtract="sub", multiply="mul", add_row="badd_row", add_col="badd_col", add_scal="badd_scal", mul_row="bmul_row",
          mul_col="bmul_col", mul_scal="bmul_scal", transpose="transpose")
RD = dict(sum_row=("rsum_row", "W"), max_row=("rmax_row", "W"), sum_col=("rsum_col", "H"))


class P:
    """Paper parameters of one board."""
    def __init__(s, b):
        B = PV.Board(b); s.B, s.b = B, b
        V = pd.read_csv(f"valops_tabela_{b}.csv").set_index("key").t_A16
        G = pd.read_csv(f"gelu2_tabela_{b}.csv").set_index("key").t_A16
        s.t_op = dict(B.t_op); s.t_op.update({k: float(V[v]) for k, v in T_SF.items()})
        s.t_op.update(sub=float(V["opf_sub"]), gelu_acc=float(G["opf_geluacc"]))
        s.eps_sync = B.eps_sync if b == "n300" else 0.0          # pJ per event
        s.er, s.ew = B.eps["r"], B.eps["w"]

    def floor(s, n, Tc): return s.B.a(n) + s.B.beta * (Tc - 60)


def predict_rows(b):
    p = P(b); B = p.B; rows = []
    N = 32768
    for k, (op, sop) in BIN.items():                      # A
        for n in NS:
            tr = 2 * B.tau("read", 2, 0, n); tw = B.tau("write", 1, 1, n); kc = B.kcopy(n)
            tmath = p.t_op[op] + (p.t_op[sop] if sop else 0)
            tc = B.t_sync + max(B.t_unpack, tmath, B.t_pack)
            tt = max(kc * max(tr, tw), tc); T = tt * math.ceil(N / n) * 1e-9
            e_op = B.e(f"fpu:{op}") + (B.e(f"sfpu:{sop}") if sop else 0)
            Edyn = (N * p.eps_sync + N * EL * (e_op + B.e_pack) + 2 * N * S_TILE * p.er + N * S_TILE * p.ew) * 1e-12
            rows.append(dict(board=b, set="A", kernel=k, cores=n, T_pred_ms=T * 1e3, t_tile_ns=tt, a60_W=B.a(n), beta=B.beta, Edyn_mJ=Edyn * 1e3,
                             limit="compute" if tc >= kc * max(tr, tw) else "read" if tr >= tw else "write"))
    H, W = 4096, 8192; ELB = H * W; NT = ELB // 1024              # B: dynamic energy only (time measured)
    for op in list(SF)[:]:
        if op == "gelu_approx": continue
        Ed = ELB * (B.e_unpack + B.e(f"sfpu:{SF[op]}") + B.e_pack) + NT * p.eps_sync + ELB * 2 * (p.er + p.ew)
        rows.append(dict(board=b, set="B", kernel=op, cores=56, Edyn_mJ=Ed * 1e-9, a60_W=B.a(56), beta=B.beta))
    for op, k in FP.items():
        rd = 1 if op == "transpose" else 2
        Ed = ELB * (B.e(f"fpu:{k}") + B.e_pack) + NT * p.eps_sync + ELB * 2 * (rd * p.er + p.ew)
        rows.append(dict(board=b, set="B", kernel=op, cores=56, Edyn_mJ=Ed * 1e-9, a60_W=B.a(56), beta=B.beta))
    for op, (k, dim) in RD.items():
        red = (W if dim == "W" else H) // 32; out = ELB / red
        Ed = ELB * B.e(f"fpu:{k}") + out * B.e_pack + NT * p.eps_sync + ELB * 2 * p.er + out * 2 * p.ew
        rows.append(dict(board=b, set="B", kernel=op, cores=56, Edyn_mJ=Ed * 1e-9, a60_W=B.a(56), beta=B.beta))
    K = 1024
    Ed = H * W * K * B.e("mac:HiFi4") + ELB * B.e_pack + NT * p.eps_sync + (H * K + K * W) * 2 * p.er + ELB * 2 * p.ew
    rows.append(dict(board=b, set="B", kernel="matmul", cores=56, Edyn_mJ=Ed * 1e-9, a60_W=B.a(56), beta=B.beta))
    # C: unary on sharded L1, 56 cores x 256 tiles (H = 14336, W = 1024); C2: binary, 128 tiles per core (H = 7168)
    for op in list(SF) + ["identity"]:
        tpc = 256; ELc = 56 * tpc * EL
        if op == "identity": e_o, t_o = 0.0, 0.0
        else: e_o, t_o = B.e(f"sfpu:{SF[op]}"), p.t_op["gelu_acc" if op == "gelu" else op]
        tc = B.t_sync + max(B.t_unpack, t_o, B.t_pack)
        Ed = ELc * (B.e_unpack + e_o + B.e_pack) + 56 * tpc * p.eps_sync
        rows.append(dict(board=b, set="C", kernel=op, cores=56, T_pred_ms=tc * tpc * 1e-6, t_tile_ns=tc, Edyn_mJ=Ed * 1e-9, a60_W=B.a(56), beta=B.beta,
                         limit="compute"))
    for op, k in (("add", "add"), ("subtract", "sub"), ("multiply", "mul")):
        tpc = 128; ELc = 56 * tpc * EL
        tc = B.t_sync + max(B.t_unpack, p.t_op[k], B.t_pack)
        Ed = ELc * (B.e(f"fpu:{k}") + B.e_pack) + 56 * tpc * p.eps_sync
        rows.append(dict(board=b, set="C2", kernel=op, cores=56, T_pred_ms=tc * tpc * 1e-6, t_tile_ns=tc, Edyn_mJ=Ed * 1e-9, a60_W=B.a(56), beta=B.beta,
                         limit="compute"))
    return pd.DataFrame(rows)


def load(root):
    """Per-run T and E per iteration and the mean chip temperature in the interval; root/<...>/<grid>/regular/program_intervals.csv."""
    out = []
    for f in sorted(Path(root).rglob("regular/program_intervals.csv")):
        rt = open(f.parents[1] / "run.txt").read(); it = int(re.search(r"iters=(\d+)", rt).group(1))
        r = list(csv.DictReader(open(f)))[0]; t0, t1 = r["interval_start"], r["interval_end"]
        Tc = [float(re.search(r"Chip ([0-9.]+)", q[2]).group(1)) for q in (l.split(" - ") for l in open(f.parent / "telemetry.txt", errors="ignore"))
              if len(q) >= 3 and "Chip ID 0" in q[1] and t0 <= q[0] <= t1]
        rep = next((x for x in f.parts if x.startswith("rep_")), "rep_1")
        out.append(dict(kernel=f.parents[2].name, grid=f.parents[1].name, rep=rep, cores=int(r["cores"]),
                        T_ms=float(r["algo_time_s_reported"]) / it * 1e3, E_mJ=float(r["energy_j_vi"]) / it * 1e3, Tc=float(np.mean(Tc)) if Tc else np.nan))
    return pd.DataFrame(out)


def compare(b):
    pr = pd.read_csv(f"predikcija_provera_v2_{b}.csv")
    D = "../data"; res = []
    rootA = f"{D}/binval/{b}" if Path(f"{D}/binval/{b}").exists() else f"{D}/binarni/{b}"
    for name, root, strip in (("A", rootA, "bin_"), ("B", f"{D}/ttnnval/{b}", "ttnn_"), ("C", f"{D}/ladttnn/{b}", "lt_"), ("C2", f"{D}/ladttnnb/{b}", "lt_")):
        m = load(root)
        if m.empty: print(f"{name}: no data in {root}"); continue
        m["kernel"] = m.kernel.str.replace(f"^{strip}", "", regex=True)
        g = m.groupby(["kernel", "grid", "cores"]).agg(T_meas_ms=("T_ms", "median"), E_meas_mJ=("E_mJ", "median"), Tc=("Tc", "median"),
                                                       reps=("T_ms", "size")).reset_index()
        q = pr[pr.set == name].drop(columns=["cores"] if name != "A" else [])
        d = g.merge(q, on=["kernel", "cores"] if name == "A" else ["kernel"], how="inner")
        fl = d.a60_W + d.beta * (d.Tc - 60)
        d["E_pred_mJ"] = fl * (d.T_pred_ms if name != "B" else d.T_meas_ms) + d.Edyn_mJ
        d["E_predTm_mJ"] = fl * d.T_meas_ms + d.Edyn_mJ
        d["errT"] = (d.T_pred_ms / d.T_meas_ms - 1) * 100 if "T_pred_ms" in d and name != "B" else np.nan
        d["errE"] = (d.E_pred_mJ / d.E_meas_mJ - 1) * 100
        d["errE_Tm"] = (d.E_predTm_mJ / d.E_meas_mJ - 1) * 100
        res.append(d)
    if not res: print(f"{b}: no measurements yet"); return
    d = pd.concat(res, ignore_index=True)
    cols = ["board", "set", "kernel", "grid", "cores", "reps", "limit", "T_pred_ms", "T_meas_ms", "errT", "E_pred_mJ", "E_meas_mJ", "errE", "errE_Tm", "Tc"]
    d[cols].round(4).to_csv(f"provera_v2_{b}.csv", index=False)
    for s, x in d.groupby("set", sort=False):
        line = [f"{b} {s:3s} {len(x):3d} pts"]
        for c, nm in (("errT", "time"), ("errE", "energy"), ("errE_Tm", "E @ meas. T")):
            v = x[c].dropna()
            if len(v): line.append(f"{nm}: {v.min():+5.1f} .. {v.max():+5.1f} % (|med| {v.abs().median():.1f}, in 10 %: {(v.abs() <= 10).sum()}/{len(v)})")
        print(" | ".join(line))
    print(d[d.errE.abs() > 10][["set", "kernel", "grid", "errT", "errE", "errE_Tm"]].round(1).to_string(index=False))


if __name__ == "__main__":
    mode, b = sys.argv[1], sys.argv[2]
    if mode == "predict":
        f = f"predikcija_provera_v2_{b}.csv"; predict_rows(b).round(6).to_csv(f, index=False, lineterminator="\n")
        h = hashlib.sha256(open(f, "rb").read()).hexdigest(); hs = hashlib.sha256(open(__file__, "rb").read()).hexdigest()
        stamp = datetime.datetime.now().isoformat(timespec="seconds")
        open(f"PREDIKCIJA_PROVERA_V2_{b}_sha256.txt", "w").write(f"{stamp}\n{f} sha256 {h}\nprovera_v2.py sha256 {hs}\n")
        print("locked", f, stamp, h)
    else:
        compare(b)
